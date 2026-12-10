"""Interfaz gráfica (Tkinter + Matplotlib) para el Simulador Termodinámico."""
import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from src.models.thermal_model import DataCenterThermalModel


class ThermalSimulatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulador Termodinámico de Data Center - Métodos Numéricos")
        self.root.geometry("1080x680")

        self.t_data = np.array([0, 3, 6, 9, 12, 15, 18, 21, 24], dtype=float)
        self.Q_data = np.array([65.0, 62.0, 68.0, 92.0, 115.0, 118.0, 105.0, 88.0, 70.0])
        self.Tamb_data = np.array([11.0, 9.5, 10.0, 16.0, 21.0, 22.5, 18.0, 14.0, 12.0])
        self.last_result = None

        self._build_ui()
        self.run_simulation()

    def _build_ui(self):
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(panel, text="Parámetros del Data Center", font=("Arial", 11, "bold")).pack(pady=(0, 8))
        self.entries = {}
        defaults = [
            ("C_th (kWh/°C)", "25.0"),
            ("UA (kW/°C)", "1.8"),
            ("K_c HVAC (kW/°C)", "12.0"),
            ("T_sup (°C)", "18.0"),
            ("T0 inicial (°C)", "22.0"),
            ("Paso h (h)", "0.05"),
            ("T_crit ASHRAE (°C)", "32.0"),
            ("Hora falla t_f (h)", "12.0"),
        ]
        for label, val in defaults:
            row = ttk.Frame(panel)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
            ent = ttk.Entry(row, width=10)
            ent.insert(0, val)
            ent.pack(side=tk.RIGHT)
            self.entries[label] = ent

        self.fault_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(panel, text="Simular falla HVAC (eta=0.25)", variable=self.fault_var).pack(pady=8)

        ttk.Button(panel, text="Cargar CSV de Telemetría", command=self.load_csv).pack(fill=tk.X, pady=3)
        ttk.Button(panel, text="Ejecutar Simulación", command=self.run_simulation).pack(fill=tk.X, pady=3)
        ttk.Button(panel, text="Exportar Resultados CSV", command=self.export_csv).pack(fill=tk.X, pady=3)

        self.status_lbl = ttk.Label(panel, text="", justify=tk.LEFT, wraplength=230, font=("Arial", 9))
        self.status_lbl.pack(pady=12, fill=tk.X)

        fig = Figure(figsize=(7.5, 6), dpi=100)
        self.ax1 = fig.add_subplot(211)
        self.ax2 = fig.add_subplot(212)
        fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            t_list, q_list, ta_list = [], [], []
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    t_list.append(float(row["tiempo_h"]))
                    q_list.append(float(row["Q_IT_kW"]))
                    ta_list.append(float(row["T_amb_C"]))
            self.t_data = np.array(t_list)
            self.Q_data = np.array(q_list)
            self.Tamb_data = np.array(ta_list)
            self.run_simulation()
        except Exception as exc:
            messagebox.showerror("Error CSV", f"No se pudo leer el archivo: {exc}")

    def run_simulation(self):
        try:
            C_th = float(self.entries["C_th (kWh/°C)"].get())
            UA = float(self.entries["UA (kW/°C)"].get())
            K_c = float(self.entries["K_c HVAC (kW/°C)"].get())
            T_sup = float(self.entries["T_sup (°C)"].get())
            T0 = float(self.entries["T0 inicial (°C)"].get())
            h = float(self.entries["Paso h (h)"].get())
            T_crit = float(self.entries["T_crit ASHRAE (°C)"].get())
            t_fault = float(self.entries["Hora falla t_f (h)"].get())

            model = DataCenterThermalModel(C_th=C_th, UA=UA, K_c=K_c, T_sup=T_sup, T0=T0)
            res_norm = model.simulate(self.t_data, self.Q_data, self.Tamb_data, h=h, fault=False, T_crit=T_crit)
            res_curr = model.simulate(self.t_data, self.Q_data, self.Tamb_data, h=h, fault=self.fault_var.get(), t_fault=t_fault, T_crit=T_crit)
            self.last_result = res_curr

            self.ax1.clear()
            self.ax1.plot(res_curr["t"], res_curr["Q_spline"], label="Spline Q_IT(t)", color="#0F4C81")
            self.ax1.scatter(self.t_data, self.Q_data, color="#C44536", zorder=5, label="Muestras PDU")
            self.ax1.set_ylabel("Potencia (kW)")
            self.ax1.set_title("Etapa 1: Reconstrucción de Carga IT por Splines Cúbicos")
            self.ax1.grid(True, linestyle="--", alpha=0.4)
            self.ax1.legend()

            self.ax2.clear()
            self.ax2.plot(res_norm["t"], res_norm["T"], label="Operación Normal", color="#008080")
            if self.fault_var.get():
                self.ax2.plot(res_curr["t"], res_curr["T"], label="Falla HVAC", color="#C44536")
            self.ax2.axhline(T_crit, color="black", linestyle="--", label=f"Límite {T_crit}°C")
            if res_curr["t_crit"] is not None:
                self.ax2.scatter([res_curr["t_crit"]], [T_crit], color="#0F4C81", marker="D", s=50, zorder=6)
            self.ax2.set_xlabel("Tiempo (h)")
            self.ax2.set_ylabel("Temperatura (°C)")
            self.ax2.set_title("Etapas 2 y 3: Evolución Térmica (RK4) y Raíz Crítica")
            self.ax2.grid(True, linestyle="--", alpha=0.4)
            self.ax2.legend()
            self.canvas.draw()

            msg = f"T_max: {res_curr['T_max']:.2f} °C (t={res_curr['t_at_Tmax']:.2f} h)\n"
            if res_curr["t_crit"] is not None:
                msg += f"Raíz t* ({T_crit}°C): {res_curr['t_crit']:.5f} h\nIteraciones NR: {len(res_curr['nr_history'])-1}"
            else:
                msg += f"No supera {T_crit} °C."
            self.status_lbl.config(text=msg)
        except Exception as exc:
            messagebox.showerror("Error de Simulación", str(exc))

    def export_csv(self):
        if not self.last_result:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["tiempo_h", "Q_IT_kW", "T_amb_C", "T_sala_C"])
            for t, q, ta, temp in zip(self.last_result["t"], self.last_result["Q_spline"], self.last_result["Tamb_spline"], self.last_result["T"]):
                writer.writerow([f"{t:.4f}", f"{q:.4f}", f"{ta:.4f}", f"{temp:.6f}"])
        messagebox.showinfo("Exportado", "Resultados guardados correctamente.")
