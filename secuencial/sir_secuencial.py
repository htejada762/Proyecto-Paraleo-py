import time
import os
import numpy as np

# Estados: 0 = Susceptible, 1 = Infectado, 2 = Removido (Recuperado/Fallecido)
S, I, R = 0, 1, 2

def inicializar_grilla(N, semilla=42, infectados_iniciales=10):
    rng = np.random.default_rng(semilla)
    grid = np.zeros((N, N), dtype=np.int8)
    # Colocar brote inicial en el centro o aleatorio
    if N <= 20:
        grid[N // 2, N // 2] = I
    else:
        xs = rng.integers(0, N, size=infectados_iniciales)
        ys = rng.integers(0, N, size=infectados_iniciales)
        grid[xs, ys] = I
    return grid, rng

def contar_vecinos_infectados(grid):
    # Padding con ceros en los bordes (frontera fija)
    padded = np.pad(grid == I, pad_width=1, mode='constant', constant_values=False)
    vecinos = (
        padded[:-2, :-2].astype(np.int8) + padded[:-2, 1:-1] + padded[:-2, 2:] +
        padded[1:-1, :-2] +                                    padded[1:-1, 2:] +
        padded[2:, :-2]   + padded[2:, 1:-1]   + padded[2:, 2:]
    )
    return vecinos

def simular_secuencial(N=1000, dias=365, p_contagio=0.25, p_rec=0.10, p_muerte=0.01,
                       semilla=42, guardar_snapshots=False, cada_n_dias=5):
    grid, rng = inicializar_grilla(N, semilla=semilla)
    
    infectados_acumulados = int(np.sum(grid == I))
    recuperados_total = 0
    muertos_total = 0
    
    # Para estimar R0 efectivo diario promedio
    r0_diarios = []
    snapshots = []
    
    t0 = time.perf_counter()
    
    for dia in range(dias):
        if guardar_snapshots and (dia % cada_n_dias == 0):
            # Guardamos versión reducida (200x200) si N=1000 para que el GIF no pese gigas
            step = max(1, N // 200)
            snapshots.append(grid[::step, ::step].copy())
            
        vecinos_I = contar_vecinos_infectados(grid)
        
        # 1. Contagio: S -> I si tiene vecinos infectados
        # Probabilidad de contagio con k vecinos: 1 - (1 - p_contagio)^k
        mask_S = (grid == S) & (vecinos_I > 0)
        prob_inf = 1.0 - (1.0 - p_contagio) ** vecinos_I[mask_S]
        nuevos_I_mask = np.zeros_like(grid, dtype=bool)
        nuevos_I_mask[mask_S] = rng.random(np.sum(mask_S)) < prob_inf
        
        # 2. Recuperación y muerte: I -> R
        mask_I = (grid == I)
        n_I_actual = int(np.sum(mask_I))
        rand_I = rng.random(n_I_actual)
        
        nuevos_muertos = rand_I < p_muerte
        nuevos_rec = (rand_I >= p_muerte) & (rand_I < (p_muerte + p_rec))
        salen_de_I = nuevos_muertos | nuevos_rec
        
        # Actualizar grilla simultáneamente
        nuevo_grid = grid.copy()
        nuevo_grid[nuevos_I_mask] = I
        idx_I = np.where(mask_I)
        nuevo_grid[idx_I[0][salen_de_I], idx_I[1][salen_de_I]] = R
        grid = nuevo_grid
        
        # Estadísticas
        n_nuevos_I = int(np.sum(nuevos_I_mask))
        infectados_acumulados += n_nuevos_I
        muertos_total += int(np.sum(nuevos_muertos))
        recuperados_total += int(np.sum(nuevos_rec))
        
        if n_I_actual > 0:
            # R_eff aproximado = (nuevos_I / I_actual) / (p_rec + p_muerte)
            r0_diarios.append((n_nuevos_I / n_I_actual) / (p_rec + p_muerte))
            
    tiempo_total = time.perf_counter() - t0
    r0_promedio = float(np.mean(r0_diarios[:30])) if r0_diarios else 0.0
    
    if guardar_snapshots:
        os.makedirs("resultados", exist_ok=True)
        np.save("resultados/snapshots_secuencial.npy", np.array(snapshots, dtype=np.int8))
        
    return {
        "tiempo": tiempo_total,
        "infectados_acumulados": infectados_acumulados,
        "recuperados": recuperados_total,
        "muertos": muertos_total,
        "R0_estimado": r0_promedio,
        "S_final": int(np.sum(grid == S)),
        "I_final": int(np.sum(grid == I)),
        "R_final": int(np.sum(grid == R)),
    }

def validar_caso_pequeno():
    print("=== VALIDACIÓN EN GRILLA PEQUEÑA (10x10, 15 días) ===")
    res = simular_secuencial(N=10, dias=15, p_contagio=0.3, p_rec=0.1, p_muerte=0.02, semilla=123)
    total_celdas = res["S_final"] + res["I_final"] + res["R_final"]
    assert total_celdas == 100, f"Error de conservación de población: {total_celdas}"
    assert res["R_final"] == res["recuperados"] + res["muertos"], "Error en conteo de removidos"
    print("Validación EXITOSA (conservación de población y transiciones correctas):")
    for k, v in res.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

if __name__ == "__main__":
    validar_caso_pequeno()
    print("\n=== CORRIDA COMPLETA SECUENCIAL (1000x1000, 365 días) ===")
    res_full = simular_secuencial(N=1000, dias=365, guardar_snapshots=True)
    for k, v in res_full.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")