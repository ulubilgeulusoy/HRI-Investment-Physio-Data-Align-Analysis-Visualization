"""Standalone interactive ACQ/XDF alignment-offset finder.

Run with: python alignment_offset_gui.py
"""
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import neurokit2 as nk
import numpy as np
import pandas as pd
import pyxdf


class OffsetFinder:
    def __init__(self, root):
        self.root = root
        root.title('ACQ / XDF Alignment Offset Finder')
        root.geometry('1250x800')
        self.acq_path = tk.StringVar()
        self.xdf_path = tk.StringVar()
        self.acq_signal = tk.StringVar()
        self.xdf_stream = tk.StringVar()
        self.xdf_signal = tk.StringVar()
        self.anchor = tk.StringVar(value='beginning')
        self.window_s = tk.DoubleVar(value=60.0)
        self.offset_s = tk.DoubleVar(value=0.0)  # ACQ second at XDF second zero
        self.step_s = tk.DoubleVar(value=0.1)
        self.show_acq = tk.BooleanVar(value=True)
        self.show_xdf = tk.BooleanVar(value=True)
        self.show_combined = tk.BooleanVar(value=True)
        self.normalize = tk.BooleanVar(value=False)
        self.readout = tk.StringVar(value='Choose files, then load signals.')
        self.acq = None
        self.acq_sr = None
        self.streams = []
        self.stream_labels = {}
        self.x_time = None
        self.x_values = None
        self.x_duration = 0.0
        self._build()

    def _build(self):
        frame = ttk.Frame(self.root, padding=10)
        frame.pack(fill='both', expand=True)
        files = ttk.LabelFrame(frame, text='Raw files', padding=8)
        files.pack(fill='x')
        ttk.Label(files, text='ACQ').grid(row=0, column=0, sticky='w')
        ttk.Entry(files, textvariable=self.acq_path, width=100).grid(row=0, column=1, sticky='we', padx=6)
        ttk.Button(files, text='Browse', command=self._pick_acq).grid(row=0, column=2)
        ttk.Label(files, text='XDF').grid(row=1, column=0, sticky='w')
        ttk.Entry(files, textvariable=self.xdf_path, width=100).grid(row=1, column=1, sticky='we', padx=6)
        ttk.Button(files, text='Browse', command=self._pick_xdf).grid(row=1, column=2)
        ttk.Button(files, text='Load Signals', command=self.load_files).grid(row=2, column=1, sticky='w', pady=(6, 0))
        files.columnconfigure(1, weight=1)

        controls = ttk.LabelFrame(frame, text='Live alignment controls', padding=8)
        controls.pack(fill='x', pady=(8, 0))
        ttk.Label(controls, text='ACQ signal').grid(row=0, column=0, sticky='w')
        self.acq_box = ttk.Combobox(controls, textvariable=self.acq_signal, state='readonly', width=28)
        self.acq_box.grid(row=0, column=1, sticky='w', padx=5)
        self.acq_box.bind('<<ComboboxSelected>>', lambda _e: self.redraw())
        ttk.Label(controls, text='XDF stream').grid(row=0, column=2, sticky='w', padx=(14, 0))
        self.stream_box = ttk.Combobox(controls, textvariable=self.xdf_stream, state='readonly', width=32)
        self.stream_box.grid(row=0, column=3, sticky='w', padx=5)
        self.stream_box.bind('<<ComboboxSelected>>', self._stream_changed)
        ttk.Label(controls, text='XDF signal').grid(row=0, column=4, sticky='w', padx=(14, 0))
        self.xdf_box = ttk.Combobox(controls, textvariable=self.xdf_signal, state='readonly', width=20)
        self.xdf_box.grid(row=0, column=5, sticky='w', padx=5)
        self.xdf_box.bind('<<ComboboxSelected>>', lambda _e: self._load_xdf_signal())

        ttk.Radiobutton(controls, text='Beginning', variable=self.anchor, value='beginning', command=self.redraw).grid(row=1, column=0, sticky='w', pady=(8, 0))
        ttk.Radiobutton(controls, text='End', variable=self.anchor, value='end', command=self.redraw).grid(row=1, column=1, sticky='w', pady=(8, 0))
        ttk.Label(controls, text='Window (s)').grid(row=1, column=2, sticky='e', pady=(8, 0))
        window = ttk.Entry(controls, textvariable=self.window_s, width=10)
        window.grid(row=1, column=3, sticky='w', padx=5, pady=(8, 0))
        window.bind('<Return>', lambda _e: self.redraw())
        ttk.Label(controls, text='Nudge (s)').grid(row=1, column=4, sticky='e', pady=(8, 0))
        step = ttk.Entry(controls, textvariable=self.step_s, width=10)
        step.grid(row=1, column=5, sticky='w', padx=5, pady=(8, 0))

        ttk.Label(controls, text='ACQ second at XDF start').grid(row=2, column=0, sticky='w', pady=(8, 0))
        offset = ttk.Entry(controls, textvariable=self.offset_s, width=14)
        offset.grid(row=2, column=1, sticky='w', padx=5, pady=(8, 0))
        offset.bind('<Return>', lambda _e: self._sync_slider_and_redraw())
        ttk.Button(controls, text='− Nudge', command=lambda: self.nudge(-1)).grid(row=2, column=2, sticky='w', pady=(8, 0))
        ttk.Button(controls, text='+ Nudge', command=lambda: self.nudge(1)).grid(row=2, column=3, sticky='w', pady=(8, 0))
        self.slider = tk.Scale(controls, from_=0, to=1, resolution=0.001, orient='horizontal', showvalue=False, command=self._slider_changed)
        self.slider.grid(row=2, column=4, columnspan=2, sticky='we', padx=5, pady=(8, 0))
        ttk.Label(controls, text='Visible plots').grid(row=3, column=0, sticky='w', pady=(8, 0))
        ttk.Checkbutton(controls, text='ACQ only', variable=self.show_acq, command=self.redraw).grid(row=3, column=1, sticky='w', pady=(8, 0))
        ttk.Checkbutton(controls, text='XDF only', variable=self.show_xdf, command=self.redraw).grid(row=3, column=2, sticky='w', pady=(8, 0))
        ttk.Checkbutton(controls, text='Combined overlay', variable=self.show_combined, command=self.redraw).grid(row=3, column=3, sticky='w', pady=(8, 0))
        ttk.Checkbutton(controls, text='Normalize signals (shape comparison)', variable=self.normalize, command=self.redraw).grid(row=3, column=4, columnspan=2, sticky='w', pady=(8, 0))
        controls.columnconfigure(5, weight=1)

        ttk.Label(frame, textvariable=self.readout, foreground='#1f4f8a').pack(anchor='w', pady=(8, 3))
        self.fig, self.ax = plt.subplots(figsize=(12, 5.5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.root.bind('<Left>', lambda _e: self.nudge(-1))
        self.root.bind('<Right>', lambda _e: self.nudge(1))

    def _pick_acq(self):
        p = filedialog.askopenfilename(filetypes=[('ACQ files', '*.acq'), ('All files', '*.*')])
        if p: self.acq_path.set(p)

    def _pick_xdf(self):
        p = filedialog.askopenfilename(filetypes=[('XDF files', '*.xdf'), ('All files', '*.*')])
        if p: self.xdf_path.set(p)

    @staticmethod
    def _labels(st, n_channels):
        try:
            channels = st['info']['desc'][0].get('channels', [{}])[0].get('channel', [])
            labels = [(z.get('label', z.get('name', ['']))[0] if isinstance(z.get('label', z.get('name', [''])), list) else z.get('label', z.get('name', ''))) for z in channels]
            if len(labels) == n_channels: return [str(x) for x in labels]
        except Exception:
            pass
        if n_channels == 2: return ['ECG', 'RSP']
        if n_channels >= 3: return ['RSP', 'EDA', 'ECG'] + [f'ch{i}' for i in range(3, n_channels)]
        return ['ECG']

    def load_files(self):
        try:
            ap, xp = self.acq_path.get().strip(), self.xdf_path.get().strip()
            if not (Path(ap).is_file() and Path(xp).is_file()): raise RuntimeError('Select valid ACQ and XDF files.')
            self.readout.set('Loading raw files…'); self.root.update_idletasks()
            self.acq, self.acq_sr = nk.read_acqknowledge(ap)
            self.acq_sr = float(self.acq_sr)
            self.streams, _ = pyxdf.load_xdf(xp, dejitter_timestamps=False)
            acq_cols = [c for c in self.acq.columns if pd.api.types.is_numeric_dtype(self.acq[c])]
            opts, self.stream_labels = [], {}
            for i, st in enumerate(self.streams):
                data = np.asarray(st['time_series']); n = data.shape[1] if data.ndim > 1 else 1
                if not n: continue
                name = st['info'].get('name', [''])[0]; typ = st['info'].get('type', [''])[0]
                key = f'{i}:{name} ({typ})'; opts.append(key); self.stream_labels[key] = self._labels(st, n)
            if not acq_cols or not opts: raise RuntimeError('No usable numeric ACQ channels or XDF streams found.')
            self.acq_box['values'] = acq_cols; self.stream_box['values'] = opts
            self.acq_signal.set(acq_cols[0]); self.xdf_stream.set(opts[0]); self._stream_changed()
        except Exception as exc:
            messagebox.showerror('Load Error', str(exc))

    def _stream_changed(self, _event=None):
        labels = self.stream_labels.get(self.xdf_stream.get(), [])
        self.xdf_box['values'] = labels
        if labels: self.xdf_signal.set(labels[0]); self._load_xdf_signal()

    def _load_xdf_signal(self):
        try:
            key, label = self.xdf_stream.get(), self.xdf_signal.get()
            if not key or not label: return
            st = self.streams[int(key.split(':', 1)[0])]; data = np.asarray(st['time_series'])
            if data.ndim == 1: data = data.reshape(-1, 1)
            self.x_values = pd.to_numeric(pd.Series(data[:, self.stream_labels[key].index(label)]), errors='coerce').to_numpy(float)
            ts = np.asarray(st['time_stamps'], float); valid = np.isfinite(ts)
            self.x_time = ts[valid] - ts[valid][0]; self.x_values = self.x_values[valid]
            self.x_duration = float(self.x_time[-1])
            maximum = max(0.0, (len(self.acq) - 1) / self.acq_sr - self.x_duration)
            self.slider.configure(to=maximum)
            self.offset_s.set(min(max(float(self.offset_s.get()), 0.0), maximum)); self.slider.set(self.offset_s.get())
            self.redraw()
        except Exception as exc:
            messagebox.showerror('Signal Error', str(exc))

    def _slider_changed(self, value):
        self.offset_s.set(float(value)); self.redraw()

    def _sync_slider_and_redraw(self):
        value = float(self.offset_s.get()); value = min(max(value, float(self.slider.cget('from'))), float(self.slider.cget('to')))
        self.offset_s.set(value); self.slider.set(value); self.redraw()

    def nudge(self, direction):
        if self.x_time is None: return
        self.offset_s.set(float(self.offset_s.get()) + direction * abs(float(self.step_s.get())))
        self._sync_slider_and_redraw()

    @staticmethod
    def _normalize(y):
        y = np.asarray(y, float); med = np.nanmedian(y); sd = np.nanstd(y)
        return (y - med) / (sd if sd > 1e-12 else 1.0)

    def redraw(self):
        if self.x_time is None or not self.acq_signal.get(): return
        try:
            width = float(self.window_s.get())
            if width <= 0: raise RuntimeError('Window must be positive.')
            lo, hi = (max(0.0, self.x_duration - width), self.x_duration) if self.anchor.get() == 'end' else (0.0, min(width, self.x_duration))
            m = (self.x_time >= lo) & (self.x_time <= hi)
            rel, xv = self.x_time[m], self.x_values[m]
            acq_time = np.arange(len(self.acq), dtype=float) / self.acq_sr
            av = pd.to_numeric(self.acq[self.acq_signal.get()], errors='coerce').to_numpy(float)
            good = np.isfinite(av)
            desired = float(self.offset_s.get()) + rel
            if len(rel) < 2 or desired[0] < 0 or desired[-1] > acq_time[-1] or np.sum(good) < 2: raise RuntimeError('The chosen offset/window is outside usable ACQ data.')
            sampled = np.interp(desired, acq_time[good], av[good])
            views = []
            if self.show_acq.get(): views.append('acq')
            if self.show_xdf.get(): views.append('xdf')
            if self.show_combined.get(): views.append('combined')
            if not views: raise RuntimeError('Select at least one visible plot.')
            self.fig.clear(); axes=[]
            for i, view in enumerate(views):
                axes.append(self.fig.add_subplot(len(views), 1, i + 1, sharex=axes[0] if axes else None))
                ax=axes[-1]
                if view == 'acq':
                    y = self._normalize(sampled) if self.normalize.get() else sampled
                    units = 'normalized amplitude' if self.normalize.get() else f'raw {self.acq_signal.get()} value'
                    ax.plot(rel-lo, y, color='#1f77b4', label=f'ACQ {self.acq_signal.get()}')
                    ax.set_title('ACQ signal at the selected placement')
                    ax.set_ylabel(units)
                elif view == 'xdf':
                    y = self._normalize(xv) if self.normalize.get() else xv
                    units = 'normalized amplitude' if self.normalize.get() else f'raw {self.xdf_signal.get()} value'
                    ax.plot(rel-lo, y, color='#ff7f0e', label=f'XDF {self.xdf_signal.get()}')
                    ax.set_title('XDF signal')
                    ax.set_ylabel(units)
                else:
                    if self.normalize.get():
                        ax.plot(rel-lo, self._normalize(sampled), color='#1f77b4', label=f'ACQ {self.acq_signal.get()}')
                        ax.plot(rel-lo, self._normalize(xv), color='#ff7f0e', label=f'XDF {self.xdf_signal.get()}', alpha=.82)
                        ax.set_ylabel('Normalized amplitude')
                    else:
                        acq_line=ax.plot(rel-lo, sampled, color='#1f77b4', label=f'ACQ {self.acq_signal.get()}')[0]
                        ax.set_ylabel(f'Raw {self.acq_signal.get()} value', color=acq_line.get_color())
                        right=ax.twinx(); xdf_line=right.plot(rel-lo, xv, color='#ff7f0e', label=f'XDF {self.xdf_signal.get()}', alpha=.82)[0]
                        right.set_ylabel(f'Raw {self.xdf_signal.get()} value', color=xdf_line.get_color())
                        ax.legend([acq_line, xdf_line], [acq_line.get_label(), xdf_line.get_label()], loc='upper right')
                    ax.set_title(f'Combined overlay — {self.anchor.get()} window, XDF {lo:.3f}–{hi:.3f} s')
                ax.grid(True, alpha=.3)
                if view != 'combined' or self.normalize.get(): ax.legend(loc='upper right')
            axes[-1].set_xlabel('Seconds within displayed window')
            self.fig.tight_layout(); self.canvas.draw_idle()
            acq_dur = acq_time[-1]; manual_delta = float(self.offset_s.get()) - (acq_dur - self.x_duration)
            self.readout.set(f'XDF starts at ACQ {float(self.offset_s.get()):.3f} s | Existing pipeline Manual t_opt delta: {manual_delta:.3f} s | Arrow keys nudge.')
        except Exception as exc:
            self.readout.set(f'Preview unavailable: {exc}')


if __name__ == '__main__':
    app = tk.Tk()
    OffsetFinder(app)
    app.mainloop()
