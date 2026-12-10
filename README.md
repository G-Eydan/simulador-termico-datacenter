# Simulador Termodinámico Transitorio de Data Center

Proyecto Final de **Métodos Numéricos** (UNSA — VI Semestre).  
Autor: **Eydan Fabricio Mayna Mollapaza** (`emayna@unsa.edu.pe`)

## Pipeline Numérico
1. **Splines Cúbicos Naturales (`src/numerics/splines.py`):** Algoritmo de Thomas O(n) para reconstruir telemetría discreta.
2. **Runge-Kutta 4to Orden (`src/numerics/rk4_solver.py`):** Integración temporal del balance térmico con error global O(h^4).
3. **Búsqueda de Raíces (`src/numerics/root_finding.py`):** Bisección + Newton-Raphson para hallar el tiempo crítico `t*` al cruzar `T_crit = 32 °C`.

## Documentación y Sustentación
- **Presentación (Diapositivas):** [Ver presentación en Canva](https://www.canva.com/design/DAHdM56ET9A/3b-kyZIfomsdrhhtND8rhg/view)

## Ejecución
```bash
pip install -r requirements.txt
python main.py
```

## Pruebas Unitarias
```bash
python -m unittest discover -s tests
```
