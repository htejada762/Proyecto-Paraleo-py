# Simulación Monte-Carlo Paralela de Epidemias (Modelo SIR 2-D)

Simulación estocástica de un brote epidémico mediante el modelo compartimental **SIR** sobre una grilla 2-D de $1000 \times 1000$ celdas ($1{,}000{,}000$ de personas) durante 365 días, implementada en versión secuencial y paralela con descomposición de dominio, *ghost-cells* y reducción paralela de estadísticas globales.

## Estructura del proyecto

```text
Proyecto_sir_paralelo/
├── secuencial/
│   └── sir_secuencial.py       # Implementación secuencial + validación en grilla 10x10
├── paralelo/
│   └── sir_paralelo.py         # Paralelización por bloques, ghost-cells, reducción y strong scaling
├── resultados/
│   ├── strong_scaling.csv      # Tiempos, speed-up, eficiencia y métricas epidemiológicas
│   ├── speedup.png             # Gráfica de strong scaling y tiempos totales
│   └── comparacion_sir.gif     # Animación side-by-side (Secuencial vs. Paralelo)
├── informe/                    # Informe técnico de 4 páginas
├── generar_animacion.py        # Script generador de la animación comparativa
└── README.md