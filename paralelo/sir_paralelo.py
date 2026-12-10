import os
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Process, Pipe, Barrier, Queue

# Estados: 0 = Susceptible, 1 = Infectado, 2 = Removido
S, I, R = 0, 1, 2


def worker_sir(rank, n_procs, fila_ini, fila_fin, N, dias, p_contagio, p_rec, p_muerte,
               semilla, conn_arriba, conn_abajo, barrier, result_queue,
               guardar_snapshots=False, cada_n_dias=5):
    """Proceso trabajador: simula un bloque de filas con ghost-cells y reducción local."""
    alto_local = fila_fin - fila_ini
    rng = np.random.default_rng(semilla + rank * 1009)

    # Grilla local CON 2 filas ghost-cells (fila 0 = halo superior, fila -1 = halo inferior)
    bloque = np.zeros((alto_local + 2, N), dtype=np.int8)

    # Inicializar infectados iniciales de forma reproducible usando la misma semilla global
    rng_init = np.random.default_rng(semilla)
    xs = rng_init.integers(0, N, size=10)
    ys = rng_init.integers(0, N, size=10)
    for x, y in zip(xs, ys):
        if fila_ini <= x < fila_fin:
            bloque[x - fila_ini + 1, y] = I

    # Estadísticas locales diarias para la reducción paralela
    nuevos_I_diarios = np.zeros(dias, dtype=np.int64)
    I_activos_diarios = np.zeros(dias, dtype=np.int64)
    infectados_init_local = int(np.sum(bloque[1:-1, :] == I))
    recuperados_local = 0
    muertos_local = 0

    snapshots_locales = []
    step = max(1, N // 200)

    # Sincronizar inicio del cronómetro (excluye overhead de spawn de Windows)
    barrier.wait()

    for dia in range(dias):
        # 1. Guardar snapshot parcial si corresponde
        if guardar_snapshots and (dia % cada_n_dias == 0):
            # Filas globales que caen en el muestreo ::step
            filas_globales = np.arange(fila_ini, fila_fin)
            mask_sample = (filas_globales % step) == 0
            if np.any(mask_sample):
                snapshots_locales.append(bloque[1:-1, :][mask_sample, ::step].copy())
            else:
                snapshots_locales.append(np.empty((0, len(range(0, N, step))), dtype=np.int8))

        # 2. INTERCAMBIO DE GHOST-CELLS (halos) con vecinos superior e inferior
        # Enviar fila frontera superior al vecino de arriba y recibir su frontera inferior
        if conn_arriba is not None:
            conn_arriba.send(bloque[1, :].copy())
        if conn_abajo is not None:
            conn_abajo.send(bloque[-2, :].copy())

        if conn_arriba is not None:
            bloque[0, :] = conn_arriba.recv()
        else:
            bloque[0, :] = 0  # Frontera superior fija

        if conn_abajo is not None:
            bloque[-1, :] = conn_abajo.recv()
        else:
            bloque[-1, :] = 0  # Frontera inferior fija

        # 3. Contar vecinos infectados (padding solo en columnas izquierda/derecha)
        inf_pad = np.pad(bloque == I, ((0, 0), (1, 1)), mode='constant', constant_values=False)
        vecinos_I = (
            inf_pad[:-2, :-2].astype(np.int8) + inf_pad[:-2, 1:-1] + inf_pad[:-2, 2:] +
            inf_pad[1:-1, :-2] +                                     inf_pad[1:-1, 2:] +
            inf_pad[2:, :-2]   + inf_pad[2:, 1:-1]   + inf_pad[2:, 2:]
        )

        interior = bloque[1:-1, :]

        # 4. Contagio: S -> I
        mask_S = (interior == S) & (vecinos_I > 0)
        n_S_riesgo = int(np.sum(mask_S))
        nuevos_I_mask = np.zeros_like(interior, dtype=bool)
        if n_S_riesgo > 0:
            prob_inf = 1.0 - (1.0 - p_contagio) ** vecinos_I[mask_S]
            nuevos_I_mask[mask_S] = rng.random(n_S_riesgo) < prob_inf

        # 5. Recuperación y muerte: I -> R
        mask_I = (interior == I)
        n_I_actual = int(np.sum(mask_I))
        I_activos_diarios[dia] = n_I_actual

        nuevo_interior = interior.copy()
        nuevo_interior[nuevos_I_mask] = I

        if n_I_actual > 0:
            rand_I = rng.random(n_I_actual)
            nuevos_muertos = rand_I < p_muerte
            nuevos_rec = (rand_I >= p_muerte) & (rand_I < (p_muerte + p_rec))
            salen_de_I = nuevos_muertos | nuevos_rec

            idx_I = np.where(mask_I)
            nuevo_interior[idx_I[0][salen_de_I], idx_I[1][salen_de_I]] = R

            muertos_local += int(np.sum(nuevos_muertos))
            recuperados_local += int(np.sum(nuevos_rec))

        bloque[1:-1, :] = nuevo_interior
        nuevos_I_diarios[dia] = int(np.sum(nuevos_I_mask))

    # 6. Enviar resultados locales para REDUCCIÓN PARALELA
    result_queue.put({
        "rank": rank,
        "infectados_init": infectados_init_local,
        "nuevos_I_diarios": nuevos_I_diarios,
        "I_activos_diarios": I_activos_diarios,
        "recuperados": recuperados_local,
        "muertos": muertos_local,
        "S_final": int(np.sum(bloque[1:-1, :] == S)),
        "I_final": int(np.sum(bloque[1:-1, :] == I)),
        "R_final": int(np.sum(bloque[1:-1, :] == R)),
        "snapshots": snapshots_locales if guardar_snapshots else None,
    })


def simular_paralelo(n_procs=4, N=1000, dias=365, p_contagio=0.25, p_rec=0.10, p_muerte=0.01,
                     semilla=42, guardar_snapshots=False, cada_n_dias=5):
    # Dividir filas en bloques equitativos
    cortes = np.linspace(0, N, n_procs + 1, dtype=int)

    # Crear Pipes entre bloques adyacentes para intercambio de ghost-cells
    pipes = [Pipe(duplex=True) for _ in range(n_procs - 1)]
    barrier = Barrier(n_procs + 1)  # +1 para el proceso maestro
    result_queue = Queue()

    procesos = []
    for rank in range(n_procs):
        conn_arriba = pipes[rank - 1][1] if rank > 0 else None
        conn_abajo = pipes[rank][0] if rank < n_procs - 1 else None

        p = Process(
            target=worker_sir,
            args=(rank, n_procs, int(cortes[rank]), int(cortes[rank + 1]), N, dias,
                  p_contagio, p_rec, p_muerte, semilla, conn_arriba, conn_abajo,
                  barrier, result_queue, guardar_snapshots, cada_n_dias)
        )
        p.start()
        procesos.append(p)

    # Esperar a que todos los workers estén listos y arrancar el cronómetro
    barrier.wait()
    t0 = time.perf_counter()

    # Recolectar resultados parciales y realizar REDUCCIÓN GLOBAL
    resultados_parciales = [result_queue.get() for _ in range(n_procs)]
    for p in procesos:
        p.join()

    # Reducción paralela (suma global sobre todos los bloques)
    resultados_parciales.sort(key=lambda x: x["rank"])
    nuevos_I_global = np.sum([r["nuevos_I_diarios"] for r in resultados_parciales], axis=0)
    I_activos_global = np.sum([r["I_activos_diarios"] for r in resultados_parciales], axis=0)

    infectados_init = sum(r["infectados_init"] for r in resultados_parciales)
    infectados_acumulados = int(infectados_init + np.sum(nuevos_I_global))
    recuperados_total = sum(r["recuperados"] for r in resultados_parciales)
    muertos_total = sum(r["muertos"] for r in resultados_parciales)
    S_final = sum(r["S_final"] for r in resultados_parciales)
    I_final = sum(r["I_final"] for r in resultados_parciales)
    R_final = sum(r["R_final"] for r in resultados_parciales)

    # Cálculo de R0 global a partir de las series reducidas
    r0_diarios = [
        (nuevos_I_global[d] / I_activos_global[d]) / (p_rec + p_muerte)
        for d in range(min(30, dias)) if I_activos_global[d] > 0
    ]
    r0_estimado = float(np.mean(r0_diarios)) if r0_diarios else 0.0

    tiempo_total = time.perf_counter() - t0

    # Reconstruir snapshots completos si se solicitó
    if guardar_snapshots:
        os.makedirs("resultados", exist_ok=True)
        n_frames = len(resultados_parciales[0]["snapshots"])
        frames_completos = [
            np.vstack([r["snapshots"][f] for r in resultados_parciales])
            for f in range(n_frames)
        ]
        np.save("resultados/snapshots_paralelo.npy", np.array(frames_completos, dtype=np.int8))

    return {
        "cores": n_procs,
        "tiempo": tiempo_total,
        "infectados_acumulados": infectados_acumulados,
        "recuperados": recuperados_total,
        "muertos": muertos_total,
        "R0_estimado": r0_estimado,
        "S_final": S_final,
        "I_final": I_final,
        "R_final": R_final,
    }


def ejecutar_strong_scaling():
    os.makedirs("resultados", exist_ok=True)
    cores_list = [1, 2, 4, 8]
    registros = []

    print("=== EXPERIMENTOS DE STRONG SCALING (1000x1000, 365 días) ===")
    t_base = None

    for c in cores_list:
        print(f"\nEjecutando con {c} core(s)...")
        # Guardamos snapshots en la corrida de 4 cores para la animación side-by-side
        res = simular_paralelo(n_procs=c, N=1000, dias=365, guardar_snapshots=(c == 4))
        if t_base is None:
            t_base = res["tiempo"]
        speedup = t_base / res["tiempo"]
        eficiencia = (speedup / c) * 100.0
        res["speedup"] = speedup
        res["eficiencia_pct"] = eficiencia
        registros.append(res)

        print(f"  Tiempo: {res['tiempo']:.4f} s | Speed-up: {speedup:.2f}x | Eficiencia: {eficiencia:.1f}%")
        print(f"  Infectados acumulados: {res['infectados_acumulados']} | R0: {res['R0_estimado']:.4f}")

    # 1. Guardar CSV con tiempos y speed-up
    csv_path = "resultados/strong_scaling.csv"
    campos = ["cores", "tiempo", "speedup", "eficiencia_pct", "infectados_acumulados",
              "recuperados", "muertos", "R0_estimado"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(registros)
    print(f"\nCSV guardado en: {csv_path}")

    # 2. Generar gráfica de Speed-up
    cores = [r["cores"] for r in registros]
    speedups = [r["speedup"] for r in registros]
    tiempos = [r["tiempo"] for r in registros]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(cores, speedups, "o-", linewidth=2, markersize=7, label="Speed-up medido")
    ax1.plot(cores, cores, "--", color="gray", label="Speed-up ideal (lineal)")
    ax1.set_title("Strong Scaling: Speed-up vs. Cores")
    ax1.set_xlabel("Número de Cores")
    ax1.set_ylabel("Speed-up ($T_1 / T_p$)")
    ax1.set_xticks(cores)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.bar([str(c) for c in cores], tiempos, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
    ax2.set_title("Tiempo Total de Ejecución (1000x1000, 365 días)")
    ax2.set_xlabel("Número de Cores")
    ax2.set_ylabel("Tiempo (segundos)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    for i, t in enumerate(tiempos):
        ax2.text(i, t + 0.1, f"{t:.2f}s", ha="center", fontweight="bold")

    plt.tight_layout()
    png_path = "resultados/speedup.png"
    plt.savefig(png_path, dpi=150)
    plt.close()
    print(f"Gráfica guardada en: {png_path}")


if __name__ == "__main__":
    ejecutar_strong_scaling()