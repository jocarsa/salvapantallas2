import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import os
import threading
import time
from PIL import Image, ImageTk


PARAM_FILE = "params_tunel.txt"
EXECUTABLE = "./tunel_cuda"
PREVIEW_FILE = "preview_tunel.png"


PARAMS = {
    "width": 1920,
    "height": 1080,
    "fps": 60,
    "duracion": 3600,

    "num_lados": 64,
    "max_capas": 260,

    "velocidad_expansion": 1.045,
    "radio_inicial": 8.0,

    "noise_strength": 0.22,
    "noise_scale": 1.7,
    "noise_octaves": 4,

    "light_radius": 460.0,
    "light_falloff_power": 2.6,
    "light_intensity": 360.0,
    "specular_intensity": 280.0,

    "light_angle_speed": 0.014,
    "light_radial_base": 0.56,
    "light_radial_amp": 0.18,
    "light_depth_base": 0.50,
    "light_depth_amp": 0.32,
    "light_radial_freq": 0.65,
    "light_depth_freq": 0.27,

    "tunnel_rotation_speed": 0.012,
    "movement_randomness": 1.2,
    "movement_damping": 0.97,

    "margin_x": 420.0,
    "margin_y": 260.0,
    "return_force": 1.8,

    "preview_frame": 100,
}


GROUPS = {
    "Vídeo": [
        "width", "height", "fps", "duracion"
    ],
    "Geometría": [
        "num_lados", "max_capas",
        "velocidad_expansion", "radio_inicial"
    ],
    "Ruido de superficie": [
        "noise_strength", "noise_scale", "noise_octaves"
    ],
    "Luz": [
        "light_radius", "light_falloff_power",
        "light_intensity", "specular_intensity",
        "light_angle_speed",
        "light_radial_base", "light_radial_amp",
        "light_depth_base", "light_depth_amp",
        "light_radial_freq", "light_depth_freq"
    ],
    "Movimiento": [
        "tunnel_rotation_speed",
        "movement_randomness",
        "movement_damping",
        "margin_x", "margin_y", "return_force"
    ],
    "Preview": [
        "preview_frame"
    ]
}


class EditorParametros:
    def __init__(self, root):
        self.root = root
        self.root.title("jocarsa | editor túnel CUDA")
        self.root.geometry("1280x760")

        self.vars = {}
        self.preview_image = None

        self.render_thread = None
        self.render_process = None
        self.render_running = False
        self.pending_render = False
        self.debounce_job = None

        self.loading = True

        self.crear_ui()
        self.cargar_si_existe()

        self.loading = False
        self.programar_preview()

    def crear_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="y")

        right = ttk.Frame(main)
        right.pack(side="right", fill="both", expand=True, padx=(14, 0))

        titulo = ttk.Label(
            left,
            text="Editor de parámetros",
            font=("Ubuntu", 16, "bold")
        )
        titulo.pack(anchor="w", pady=(0, 10))

        canvas = tk.Canvas(left, width=470, highlightthickness=0)
        scroll = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)

        self.form = ttk.Frame(canvas)

        self.form.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.form, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)

        canvas.pack(side="left", fill="y", expand=False)
        scroll.pack(side="right", fill="y")

        for grupo, claves in GROUPS.items():
            frame = ttk.LabelFrame(self.form, text=grupo, padding=10)
            frame.pack(fill="x", pady=7)

            for clave in claves:
                fila = ttk.Frame(frame)
                fila.pack(fill="x", pady=3)

                label = ttk.Label(fila, text=clave, width=28)
                label.pack(side="left")

                var = tk.StringVar(value=str(PARAMS[clave]))
                var.trace_add("write", self.on_param_change)

                entrada = ttk.Entry(fila, textvariable=var)
                entrada.pack(side="left", fill="x", expand=True)

                self.vars[clave] = var

        preview_title = ttk.Label(
            right,
            text="Preview automático",
            font=("Ubuntu", 16, "bold")
        )
        preview_title.pack(anchor="w", pady=(0, 6))

        self.status = ttk.Label(
            right,
            text="Esperando cambios...",
            foreground="#555"
        )
        self.status.pack(anchor="w", pady=(0, 10))

        self.preview_panel = ttk.Label(
            right,
            text="Generando preview...",
            anchor="center"
        )
        self.preview_panel.pack(fill="both", expand=True)

    def on_param_change(self, *args):
        if self.loading:
            return

        self.guardar_silencioso()
        self.programar_preview()

    def programar_preview(self):
        if self.debounce_job:
            self.root.after_cancel(self.debounce_job)

        self.debounce_job = self.root.after(
            450,
            self.lanzar_preview_async
        )

    def guardar_silencioso(self):
        try:
            with open(PARAM_FILE, "w", encoding="utf-8") as f:
                for clave in PARAMS:
                    valor = self.vars[clave].get().strip()
                    f.write(f"{clave}={valor}\n")

            self.status.config(
                text=f"TXT guardado automáticamente: {time.strftime('%H:%M:%S')}"
            )

        except Exception as e:
            self.status.config(text="Error guardando TXT")
            print(e)

    def cargar_si_existe(self):
        if not os.path.exists(PARAM_FILE):
            return

        with open(PARAM_FILE, "r", encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()

                if not linea or linea.startswith("#"):
                    continue

                if "=" not in linea:
                    continue

                clave, valor = linea.split("=", 1)
                clave = clave.strip()
                valor = valor.strip()

                if clave in self.vars:
                    self.vars[clave].set(valor)

    def lanzar_preview_async(self):
        self.guardar_silencioso()

        if self.render_running:
            self.pending_render = True

            if self.render_process:
                try:
                    self.render_process.terminate()
                except Exception:
                    pass

            return

        self.render_running = True
        self.pending_render = False
        self.status.config(text="Generando preview...")

        self.render_thread = threading.Thread(
            target=self.generar_preview_worker,
            daemon=True
        )
        self.render_thread.start()

    def generar_preview_worker(self):
        try:
            self.render_process = subprocess.Popen(
                [
                    EXECUTABLE,
                    "--params",
                    PARAM_FILE,
                    "--preview"
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            stdout, stderr = self.render_process.communicate()

            if self.render_process.returncode != 0:
                print(stderr)
                self.root.after(
                    0,
                    lambda: self.status.config(text="Error generando preview")
                )
            else:
                self.root.after(0, self.cargar_preview)

        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror("Error", str(e))
            )

        finally:
            self.render_process = None
            self.render_running = False

            if self.pending_render:
                self.pending_render = False
                self.root.after(120, self.lanzar_preview_async)

    def cargar_preview(self):
        if not os.path.exists(PREVIEW_FILE):
            self.status.config(text="No se encontró preview_tunel.png")
            return

        try:
            img = Image.open(PREVIEW_FILE).convert("RGB")

            panel_w = self.preview_panel.winfo_width()
            panel_h = self.preview_panel.winfo_height()

            if panel_w < 10:
                panel_w = 760

            if panel_h < 10:
                panel_h = 520

            img.thumbnail(
                (panel_w, panel_h),
                Image.Resampling.LANCZOS
            )

            self.preview_image = ImageTk.PhotoImage(img)

            self.preview_panel.config(
                image=self.preview_image,
                text=""
            )

            self.status.config(
                text=f"Preview actualizado: {time.strftime('%H:%M:%S')}"
            )

        except Exception as e:
            self.status.config(text="Error cargando imagen")
            print(e)


if __name__ == "__main__":
    root = tk.Tk()
    app = EditorParametros(root)
    root.mainloop()
