#!/usr/bin/env python3
"""AURALIS desktop GUI: DFN2 WAV and microphone-segment enhancement."""
from __future__ import annotations
import threading, time, traceback, sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import sounddevice as sd
import soundfile as sf
from df.enhance import init_df
from auralis_run import process_wav, RESULTS

class AuralisApp:
    def __init__(self, root):
        self.root=root
        root.title("AURALIS | AI Speech Enhancement")
        root.geometry("920x690"); root.minsize(780,580); root.configure(bg="#0b1220")
        self.input_path=None; self.output_path=None; self.record_stream=None
        self.model_choice=tk.StringVar(value="DFN2 (Primary)")
        self.record_blocks=[]; self.record_lock=threading.Lock()
        self.recording=False; self.processing=False
        self.input_devices={"System default":None}; self.output_devices={"System default":None}
        self.input_choice=tk.StringVar(value="System default")
        self.output_choice=tk.StringVar(value="System default")
        self.status=tk.StringVar(value="Ready. Choose a WAV file or record from a microphone.")
        self.source_text=tk.StringVar(value="No input selected")
        self.result_text=tk.StringVar(value="No enhanced output yet")
        style=ttk.Style()
        try: style.theme_use("clam")
        except tk.TclError: pass
        style.configure("TButton",padding=8,font=("Segoe UI",10,"bold"))
        self.build(); self.refresh_devices()
        root.protocol("WM_DELETE_WINDOW",self.close)

    def build(self):
        head=tk.Frame(self.root,bg="#111b2e",padx=24,pady=20); head.pack(fill="x")
        tk.Label(head,text="AURALIS",bg="#111b2e",fg="white",font=("Segoe UI",27,"bold")).pack(anchor="w")
        tk.Label(head,text="AI-BASED DIGITAL SPEECH ENHANCEMENT",bg="#111b2e",fg="#80aaff",font=("Segoe UI",11,"bold")).pack(anchor="w")
        body=tk.Frame(self.root,bg="#0b1220",padx=24,pady=18); body.pack(fill="both",expand=True)
        tk.Label(body,text="DUAL-MODEL SPEECH ENHANCEMENT",bg="#162238",fg="#dbe7ff",font=("Segoe UI",12,"bold"),padx=14,pady=12).pack(fill="x")
        devices=tk.LabelFrame(body,text="Audio devices",bg="#0b1220",fg="#9dbaff",padx=12,pady=10); devices.pack(fill="x",pady=14)
        tk.Label(devices,text="Microphone",bg="#0b1220",fg="#dbe7ff").grid(row=0,column=0,sticky="w")
        self.in_combo=ttk.Combobox(devices,textvariable=self.input_choice,state="readonly",width=48); self.in_combo.grid(row=0,column=1,padx=8,pady=4,sticky="ew")
        tk.Label(devices,text="Output",bg="#0b1220",fg="#dbe7ff").grid(row=1,column=0,sticky="w")
        self.out_combo=ttk.Combobox(devices,textvariable=self.output_choice,state="readonly",width=48); self.out_combo.grid(row=1,column=1,padx=8,pady=4,sticky="ew")
        ttk.Button(devices,text="Refresh",command=self.refresh_devices).grid(row=0,column=2,rowspan=2,padx=8)
        devices.grid_columnconfigure(1,weight=1)
        source=tk.LabelFrame(body,text="Input audio",bg="#0b1220",fg="#9dbaff",padx=12,pady=12); source.pack(fill="x",pady=7)
        ttk.Button(source,text="Choose WAV file",command=self.choose_file).pack(side="left")
        ttk.Button(source,text="Start microphone",command=self.start_recording).pack(side="left",padx=7)
        self.stop_btn=ttk.Button(source,text="Stop & use recording",command=self.stop_recording,state="disabled"); self.stop_btn.pack(side="left")
        tk.Label(source,textvariable=self.source_text,bg="#0b1220",fg="#c5d3ec",wraplength=800,justify="left").pack(anchor="w",pady=(12,0))
        actions=tk.Frame(body,bg="#0b1220"); actions.pack(fill="x",pady=15)
        ttk.Label(actions,text="Model:",background="#0b1220",foreground="#dbe7ff").pack(side="left",padx=(0,6))
        self.model_combo=ttk.Combobox(actions,textvariable=self.model_choice,state="readonly",values=["DFN2 (Primary)","GTCRN (Backup)"],width=20); self.model_combo.pack(side="left",padx=(0,10))
        self.enhance_btn=ttk.Button(actions,text="ENHANCE",command=self.enhance); self.enhance_btn.pack(side="left")
        self.play_in_btn=ttk.Button(actions,text="Play original",command=lambda:self.play(self.input_path),state="disabled"); self.play_in_btn.pack(side="left",padx=8)
        self.play_out_btn=ttk.Button(actions,text="Play enhanced",command=lambda:self.play(self.output_path),state="disabled"); self.play_out_btn.pack(side="left")
        result=tk.LabelFrame(body,text="Output",bg="#0b1220",fg="#9dbaff",padx=12,pady=10); result.pack(fill="x",pady=8)
        tk.Label(result,textvariable=self.result_text,bg="#0b1220",fg="#c5d3ec",wraplength=800,justify="left").pack(anchor="w")
        self.progress=ttk.Progressbar(body,mode="indeterminate"); self.progress.pack(fill="x",pady=10)
        tk.Label(body,textvariable=self.status,bg="#162238",fg="#7ee2a8",font=("Segoe UI",10,"bold"),padx=12,pady=12,wraplength=800,justify="left").pack(fill="x")
        tk.Label(self.root,text="Microphone capture is enhanced after Stop. This is segment processing, not zero-latency streaming or physical ANC.",bg="#111b2e",fg="#aebdd5",padx=10,pady=9,font=("Segoe UI",9)).pack(fill="x")

    def refresh_devices(self):
        try:
            ds=sd.query_devices(); self.input_devices={"System default":None}; self.output_devices={"System default":None}
            for i,d in enumerate(ds):
                name=str(d.get("name",f"Device {i}"))
                if int(d.get("max_input_channels",0))>0:self.input_devices[f"[{i}] {name}"]=i
                if int(d.get("max_output_channels",0))>0:self.output_devices[f"[{i}] {name}"]=i
            self.in_combo["values"]=list(self.input_devices); self.out_combo["values"]=list(self.output_devices)
            if self.input_choice.get() not in self.input_devices:self.input_choice.set("System default")
            if self.output_choice.get() not in self.output_devices:self.output_choice.set("System default")
            self.status.set("Audio device list refreshed.")
        except Exception as e:self.status.set(f"Audio device enumeration failed: {e}")

    def choose_file(self):
        name=filedialog.askopenfilename(title="Choose WAV audio",filetypes=[("WAV audio","*.wav"),("All files","*.*")])
        if name:
            self.input_path=Path(name); self.source_text.set(str(self.input_path))
            self.play_in_btn.configure(state="normal"); self.status.set("WAV selected. Press Enhance with DFN2.")

    def start_recording(self):
        if self.processing or self.recording:return
        try:
            device=self.input_devices.get(self.input_choice.get())
            info=sd.query_devices(device,"input"); rate=int(round(float(info["default_samplerate"]))) or 48000
            self.record_blocks=[]; self.recording=True
            def callback(indata,frames,time_info,status):
                if status:self.root.after(0,lambda s=str(status):self.status.set(f"Audio input status: {s}"))
                block=np.asarray(indata,dtype=np.float32).copy()
                if block.ndim==2:block=block.mean(axis=1)
                with self.record_lock:self.record_blocks.append(block)
            self.record_stream=sd.InputStream(device=device,samplerate=rate,channels=1,dtype="float32",blocksize=0,callback=callback)
            self.record_stream.start(); self.capture_rate=rate
            self.stop_btn.configure(state="normal"); self.enhance_btn.configure(state="disabled")
            self.status.set(f"Recording at {rate} Hz. Speak, then press Stop & use recording.")
        except Exception as e:
            self.recording=False; self.status.set(f"Microphone error: {e}"); messagebox.showerror("Microphone error",str(e))

    def stop_recording(self):
        if not self.recording:return
        try:
            self.recording=False
            if self.record_stream:self.record_stream.stop(); self.record_stream.close(); self.record_stream=None
            with self.record_lock: blocks=list(self.record_blocks)
            if not blocks:raise RuntimeError("No audio captured. Check the selected microphone.")
            audio=np.concatenate(blocks).astype(np.float32)
            if not np.isfinite(audio).all():raise RuntimeError("Microphone returned invalid samples.")
            RESULTS.mkdir(parents=True,exist_ok=True); stamp=time.strftime("%Y%m%d_%H%M%S")
            self.input_path=RESULTS/f"microphone_{stamp}.wav"
            sf.write(str(self.input_path),np.clip(audio,-1,1),self.capture_rate,subtype="PCM_16")
            self.source_text.set(f"{self.input_path} ({len(audio)/self.capture_rate:.1f} seconds)")
            self.play_in_btn.configure(state="normal"); self.enhance_btn.configure(state="normal"); self.stop_btn.configure(state="disabled")
            self.status.set("Recording saved. Select DFN2 or GTCRN, then press Enhance.")
        except Exception as e:
            self.stop_btn.configure(state="disabled"); self.enhance_btn.configure(state="normal")
            self.status.set(f"Recording save failed: {e}"); messagebox.showerror("Recording error",str(e))

    def enhance(self):
        if self.processing or self.recording:return
        if self.input_path is None or not self.input_path.is_file():
            messagebox.showwarning("Input required","Choose a WAV file or record microphone audio first."); return
        self.processing=True; self.enhance_btn.configure(state="disabled")
        self.play_in_btn.configure(state="disabled"); self.play_out_btn.configure(state="disabled")
        selected=self.model_choice.get()
        self.progress.start(12); self.status.set(f"Loading {selected} and enhancing audio. First model load may take longer.")
        source=self.input_path; stamp=time.strftime("%Y%m%d_%H%M%S")
        output=RESULTS/f"{source.stem}_auralis_{'gtcrn' if selected.startswith('GTCRN') else 'dfn2'}_{stamp}.wav"
        checkpoint=Path(__file__).resolve().parent/"models"/"checkpoints"/"model_trained_on_dns3.tar"
        def run_gtcrn():
            from src.inference.gtcrn_backend import GTCRNBackend
            from scipy.signal import resample_poly
            from math import gcd
            audio,rate=sf.read(str(source),dtype="float32",always_2d=False)
            if audio.ndim>1: audio=audio.mean(axis=1)
            audio=np.asarray(audio,dtype=np.float32)
            if rate!=16000:
                g=gcd(int(rate),16000); audio16=resample_poly(audio,16000//g,int(rate)//g).astype(np.float32)
            else: audio16=audio
            enhanced16=GTCRNBackend(checkpoint).enhance(audio16,16000)
            if rate!=16000:
                g=gcd(16000,int(rate)); enhanced=resample_poly(enhanced16,int(rate)//g,16000//g).astype(np.float32)
                enhanced=enhanced[:len(audio)]
                if len(enhanced)<len(audio): enhanced=np.pad(enhanced,(0,len(audio)-len(enhanced)))
            else: enhanced=enhanced16
            sf.write(str(output),np.clip(enhanced,-1,1),int(rate),subtype="PCM_16")
            return output
        def worker():
            used_model="DFN2"
            try:
                if selected.startswith("GTCRN"):
                    try:
                        result=run_gtcrn(); used_model="GTCRN"
                    except Exception as gt_error:
                        print(f"[AURALIS] GTCRN unavailable/failed; falling back to DFN2: {gt_error}",file=sys.stderr,flush=True)
                        model,state,_=init_df("DeepFilterNet2")
                        result=process_wav(source,output,model,state); used_model="DFN2 (fallback)"
                else:
                    try:
                        model,state,_=init_df("DeepFilterNet2")
                        result=process_wav(source,output,model,state)
                    except Exception as dfn_error:
                        try:
                            result=run_gtcrn(); used_model="GTCRN (fallback)"
                        except Exception as gt_error:
                            raise RuntimeError(f"DFN2 failed: {dfn_error}; GTCRN fallback failed: {gt_error}") from dfn_error
                self.root.after(0,lambda p=result,m=used_model:self.enhance_complete(p,m))
            except Exception as e:
                detail=traceback.format_exc()
                print(detail, file=sys.stderr, flush=True)
                self.root.after(0,lambda err=str(e),trace=detail:self.enhance_failed(err,trace))
        threading.Thread(target=worker,daemon=True).start()

    def enhance_complete(self,path,model_name="DFN2"):
        self.processing=False; self.progress.stop(); self.output_path=path
        self.result_text.set(str(path)); self.play_in_btn.configure(state="normal")
        self.play_out_btn.configure(state="normal"); self.enhance_btn.configure(state="normal")
        self.status.set(f"Enhancement complete using {model_name}. Play and compare original with enhanced audio.")

    def enhance_failed(self,error,detail):
        self.processing=False; self.progress.stop(); self.enhance_btn.configure(state="normal")
        if self.input_path and self.input_path.exists():self.play_in_btn.configure(state="normal")
        self.status.set(f"Enhancement failed: {error}")
        messagebox.showerror("AURALIS enhancement failed",error+"\n\nSee terminal output for details.")

    def play(self,path):
        if path is None or not path.is_file():return
        def worker():
            try:
                audio,rate=sf.read(str(path),dtype="float32")
                if audio.ndim>1:audio=audio.mean(axis=1)
                device=self.output_devices.get(self.output_choice.get())
                sd.play(audio,int(rate),device=device); sd.wait()
                self.root.after(0,lambda:self.status.set(f"Playback finished: {path.name}"))
            except Exception as e:self.root.after(0,lambda err=str(e):messagebox.showerror("Playback error",err))
        threading.Thread(target=worker,daemon=True).start()

    def close(self):
        try:
            if self.record_stream:self.record_stream.stop(); self.record_stream.close()
        except Exception:pass
        try:sd.stop()
        except Exception:pass
        self.root.destroy()

def main():
    root=tk.Tk(); AuralisApp(root); root.mainloop()

if __name__=="__main__":main()
