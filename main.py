"""Punto de entrada del Simulador Termodinámico de Data Center."""
import tkinter as tk
from src.ui.app_gui import ThermalSimulatorApp


def main():
    root = tk.Tk()
    ThermalSimulatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
