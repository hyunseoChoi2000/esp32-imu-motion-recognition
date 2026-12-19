#!/usr/bin/env python3
"""IMU 데이터 수집기 — ESP32 보드에서 시리얼로 오는 IMU CSV 스트림을 받아
라벨별 CSV 파일로 저장하는 GUI 도구.

보드가 시리얼로 계속 찍어주는 줄 형식: timestamp_us,ax,ay,az,gx,gy,gz
(main/i2c_basic_example_main.c의 motion_task에서 printf로 출력)

실행:
    tools/.venv/bin/python tools/imu_collector.py
"""
import csv
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import serial
import serial.tools.list_ports

COLUMNS = ["_us", "ax", "ay", "az", "gx", "gy", "gz"]
BAUD = 115200


class ImuCollectorApp:
    def __init__(self, root):
        self.root = root
        root.title("IMU 데이터 수집기")

        self.ser = None
        self.reader_thread = None
        self.stop_reading = threading.Event()

        self.recording = False
        self.rec_buffer = []
        self.rec_start_time = None

        self.rx_count = 0
        self.err_count = 0
        self.hz_window = []

        self._build_ui()
        self._refresh_ports()
        self._poll_ui()

    # ---------- UI ----------
    def _build_ui(self):
        conn = tk.LabelFrame(self.root, text="연결")
        conn.grid(row=0, column=0, sticky="ew", padx=8, pady=6)

        tk.Label(conn, text="포트").grid(row=0, column=0, sticky="w")
        self.port_var = tk.StringVar()
        self.port_combo = tk.OptionMenu(conn, self.port_var, "")
        self.port_combo.config(width=20)
        self.port_combo.grid(row=0, column=1, padx=4)
        tk.Button(conn, text="새로고침", command=self._refresh_ports).grid(row=0, column=2, padx=4)
        self.connect_btn = tk.Button(conn, text="연결", command=self._toggle_connect)
        self.connect_btn.grid(row=0, column=3, padx=4)
        self.status_var = tk.StringVar(value="○ 연결 안됨")
        tk.Label(conn, textvariable=self.status_var).grid(row=0, column=4, padx=8)

        stream = tk.LabelFrame(self.root, text="스트림")
        stream.grid(row=1, column=0, sticky="ew", padx=8, pady=6)
        self.hz_var = tk.StringVar(value="-- Hz")
        tk.Label(stream, textvariable=self.hz_var, font=("", 14, "bold")).grid(row=0, column=0, padx=4, sticky="w")
        self.rx_var = tk.StringVar(value="수신 0줄")
        tk.Label(stream, textvariable=self.rx_var).grid(row=0, column=1, padx=12)
        self.err_var = tk.StringVar(value="오류 0줄")
        tk.Label(stream, textvariable=self.err_var).grid(row=0, column=2, padx=12)
        tk.Label(stream, text="열: " + ",".join(COLUMNS)).grid(row=0, column=3, padx=12)

        save = tk.LabelFrame(self.root, text="저장")
        save.grid(row=2, column=0, sticky="ew", padx=8, pady=6)
        tk.Label(save, text="폴더").grid(row=0, column=0, sticky="w")
        self.folder_var = tk.StringVar(value=os.path.join(os.getcwd(), "data"))
        tk.Entry(save, textvariable=self.folder_var, width=40).grid(row=0, column=1, padx=4)
        tk.Button(save, text="변경", command=self._choose_folder).grid(row=0, column=2, padx=4)

        tk.Label(save, text="파일명(라벨)").grid(row=1, column=0, sticky="w")
        self.label_var = tk.StringVar(value="idle")
        self.label_var.trace_add("write", lambda *a: self._update_next_name())
        tk.Entry(save, textvariable=self.label_var, width=20).grid(row=1, column=1, sticky="w", padx=4)
        self.next_name_var = tk.StringVar(value="")
        tk.Label(save, textvariable=self.next_name_var).grid(row=1, column=2, columnspan=2, sticky="w")

        self.rec_btn = tk.Button(self.root, text="● REC (Space)", font=("", 14, "bold"),
                                  bg="#c0392b", fg="white", command=self._toggle_recording, height=2)
        self.rec_btn.grid(row=3, column=0, sticky="ew", padx=8, pady=6)
        self.root.bind("<space>", self._on_space)

        mon = tk.LabelFrame(self.root, text="모니터")
        mon.grid(row=0, column=1, rowspan=4, sticky="nsew", padx=8, pady=6)
        self.monitor = tk.Text(mon, width=60, height=20, state="disabled")
        self.monitor.grid(row=0, column=0, sticky="nsew")

        recent = tk.LabelFrame(self.root, text="최근 저장")
        recent.grid(row=4, column=0, columnspan=2, sticky="ew", padx=8, pady=6)
        self.recent_list = tk.Listbox(recent, width=90, height=6)
        self.recent_list.grid(row=0, column=0)

        self.root.columnconfigure(1, weight=1)
        self._update_next_name()

    # ---------- Port handling ----------
    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        menu = self.port_combo["menu"]
        menu.delete(0, "end")
        for p in ports:
            menu.add_command(label=p, command=lambda v=p: self.port_var.set(v))
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])

    def _toggle_connect(self):
        if self.ser is None:
            port = self.port_var.get()
            if not port:
                messagebox.showerror("오류", "포트를 선택하세요")
                return
            try:
                self.ser = serial.Serial(port, BAUD, timeout=0.5)
            except Exception as e:
                messagebox.showerror("연결 실패", str(e))
                return
            self.stop_reading.clear()
            self.reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self.reader_thread.start()
            self.status_var.set("● 연결됨")
            self.connect_btn.config(text="끊기")
        else:
            self.stop_reading.set()
            if self.reader_thread:
                self.reader_thread.join(timeout=1)
            self.ser.close()
            self.ser = None
            self.status_var.set("○ 연결 안됨")
            self.connect_btn.config(text="연결")

    # ---------- Serial reading (background thread) ----------
    def _read_loop(self):
        while not self.stop_reading.is_set():
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                break
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 7 or not all(p.lstrip("-").isdigit() for p in parts):
                continue  # ESP_LOG lines etc.; ignore anything that isn't pure CSV
            self.rx_count += 1
            now = time.time()
            self.hz_window.append(now)
            self.hz_window = [t for t in self.hz_window if now - t < 1.0]
            self._append_monitor(line)
            if self.recording:
                self.rec_buffer.append(parts)

    def _append_monitor(self, line):
        self.monitor.after(0, self._append_monitor_ui, line)

    def _append_monitor_ui(self, line):
        self.monitor.config(state="normal")
        self.monitor.insert("end", line + "\n")
        lines = int(self.monitor.index("end-1c").split(".")[0])
        if lines > 500:
            self.monitor.delete("1.0", "2.0")
        self.monitor.see("end")
        self.monitor.config(state="disabled")

    # ---------- Recording ----------
    def _on_space(self, event):
        """Ignore the shortcut while typing in an Entry/Text so spaces work normally there."""
        if isinstance(event.widget, (tk.Entry, tk.Text)):
            return
        self._toggle_recording()

    def _toggle_recording(self):
        if not self.recording:
            self.recording = True
            self.rec_buffer = []
            self.rec_start_time = time.time()
            self.rec_btn.config(text="■ STOP (Space)", bg="#27ae60")
        else:
            self.recording = False
            self.rec_btn.config(text="● REC (Space)", bg="#c0392b")
            self._save_recording()

    def _save_recording(self):
        if not self.rec_buffer:
            messagebox.showwarning(
                "저장 안됨",
                "녹화된 데이터가 없습니다.\n포트에 '연결'되어 있는지, '수신' 카운트가 올라가고 있는지 확인하세요.",
            )
            return
        folder = self.folder_var.get()
        os.makedirs(folder, exist_ok=True)
        label = self.label_var.get() or "data"
        n = 1
        while os.path.exists(os.path.join(folder, f"{label}_{n:02d}.csv")):
            n += 1
        path = os.path.join(folder, f"{label}_{n:02d}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(self.rec_buffer)
        duration = time.time() - self.rec_start_time
        self.recent_list.insert(0, f"{os.path.basename(path)}   {duration:.2f}s   {len(self.rec_buffer)}줄")
        self._update_next_name()

    def _update_next_name(self):
        folder = self.folder_var.get()
        label = self.label_var.get() or "data"
        n = 1
        if os.path.isdir(folder):
            while os.path.exists(os.path.join(folder, f"{label}_{n:02d}.csv")):
                n += 1
        self.next_name_var.set(f"다음 → {label}_{n:02d}.csv")

    def _choose_folder(self):
        d = filedialog.askdirectory(initialdir=self.folder_var.get())
        if d:
            self.folder_var.set(d)
            self._update_next_name()

    # ---------- Periodic UI refresh ----------
    def _poll_ui(self):
        hz = len(self.hz_window)
        self.hz_var.set(f"{hz:.2f} Hz" if hz else "-- Hz")
        self.rx_var.set(f"수신 {self.rx_count}줄")
        self.err_var.set(f"오류 {self.err_count}줄")
        self.root.after(300, self._poll_ui)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImuCollectorApp(root)
    root.mainloop()
