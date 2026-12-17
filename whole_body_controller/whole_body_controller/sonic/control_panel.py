"""Single-window Newton operator UI: 9 starts, WASD drives, Space stops, R records."""
import ctypes
import json
import os
from pathlib import Path
import pty
import queue
import signal
import subprocess
import threading
import time
import tkinter as tk
from tkinter import font, ttk


class StartupState:
    def __init__(self):
        self.initialized = self.control = self.planner = False
        self.start_requested = self.planner_requested = False
        self.error = None

    def feed(self, line):
        if 'Init Done' in line:
            self.initialized = True
        if 'transitioning to CONTROL state' in line:
            self.control = True
        if 'Planner initialized successfully!' in line:
            self.planner = True
        if 'Planner failed to initialize' in line:
            self.error = 'Walking planner failed to initialize; restart and check sonic_control.log'


def main(preview=False):
    from .drive_keyboard import Drive
    import cv2
    from gear_sonic.camera.sensor_server import ImageMessageSchema, SensorClient

    repo = Path(__file__).resolve().parents[2]
    pico_mode = os.environ.get('SONIC_INPUT_TYPE', 'keyboard') == 'zmq_manager'
    scene_lifecycle = os.environ.get('SONIC_SCENE_LIFECYCLE') == '1'
    # Register the delivered font without installing anything into the host system.
    try:
        fc = ctypes.CDLL('libfontconfig.so.1')
        fc.FcConfigGetCurrent.restype = ctypes.c_void_p
        fc.FcConfigAppFontAddFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        fc.FcConfigAppFontAddFile(fc.FcConfigGetCurrent(),
                                 str(repo / 'runtime/fonts/NotoSansCJK-Regular.ttc').encode())
    except OSError:
        pass
    root = tk.Tk()
    root.title('Whole-body control panel · Newton / SONIC')
    root.geometry('1080x740')
    root.minsize(900, 680)
    root.configure(bg='#f3f5f9')
    families = font.families(root)
    family = 'Noto Sans CJK SC' if 'Noto Sans CJK SC' in families else 'DejaVu Sans'
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
        font.nametofont(name).configure(family=family, size=11)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('TFrame', background='#f3f5f9')
    style.configure('TLabel', background='#f3f5f9', foreground='#253047', font=(family, 11))
    style.configure('Title.TLabel', font=(family, 22, 'bold'))
    style.configure('Muted.TLabel', foreground='#69758a', font=(family, 10))
    style.configure('TButton', font=(family, 11), padding=(16, 12))
    style.configure('Accent.TButton', background='#2563eb', foreground='white')
    style.map('Accent.TButton', background=[('active', '#1d4ed8'), ('disabled', '#ccd4e2')],
              foreground=[('disabled', '#68758b')])
    style.configure('Record.TButton', background='#fff0f1', foreground='#b4233b')
    page = ttk.Frame(root, padding=24)
    page.pack(fill='both', expand=True)
    ttk.Label(page, text='Whole-body control panel', style='Title.TLabel').pack(anchor='w')
    ttk.Label(page, text=os.environ.get('SONIC_OPERATOR_LABEL', 'NEWTON  /  SONIC  /  G1 + INSPIRE     ·     simulation only'),
              style='Muted.TLabel').pack(anchor='w', pady=(2, 16))
    phase = tk.StringVar(value='Preparing models and controller; the first launch may take a few minutes...')
    status = tk.StringVar(value='Initializing automatically; no need to press ] or Enter')
    ttk.Label(page, textvariable=phase, font=(family, 13, 'bold'), wraplength=850).pack(anchor='w')
    ttk.Label(page, textvariable=status, style='Muted.TLabel').pack(anchor='w', pady=(4, 12))
    actions = ttk.Frame(page)
    actions.pack(fill='x', pady=(0, 16))
    for i in range(3):
        actions.columnconfigure(i, weight=1, uniform='buttons')
    start_button = ttk.Button(actions, text='9  ·  Release and start', style='Accent.TButton')
    record_button = ttk.Button(actions, text='R  ·  Start recording', style='Record.TButton')
    stop_button = ttk.Button(actions, text='Space  ·  Stop moving')
    if pico_mode:
        stop_button.configure(text='Space · End PICO session')
    for i, button in enumerate((start_button, record_button, stop_button)):
        button.grid(row=0, column=i, sticky='ew', padx=(0 if i == 0 else 8, 0))
    restore_button = ttk.Button(actions, text='Restore scene')
    randomize_button = ttk.Button(actions, text='New scene')
    if scene_lifecycle:
        restore_button.grid(row=1, column=0, sticky='ew', pady=(8, 0))
        randomize_button.grid(row=1, column=1, sticky='ew', padx=(8, 0), pady=(8, 0))
    previews = ttk.Frame(page)
    previews.pack(fill='both', expand=True)
    image_labels = {}
    left_title = 'Chest camera · D455 RGB' if os.environ.get('NEWTON_LEFT_VIEW') == 'chest' else 'Robot view'
    preview_views = [('third_person', left_title)]
    if os.environ.get('NEWTON_HEAD_CAMERA_ENABLED', '1') != '0':
        preview_views.append(('head_camera', 'Head camera · D455 nominal RGB'))
    for i, (name, title) in enumerate(preview_views):
        previews.columnconfigure(i, weight=1, uniform='views')
        card = ttk.Frame(previews)
        card.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 12, 0))
        ttk.Label(card, text=title, font=(family, 11, 'bold')).pack(anchor='w', pady=(0, 8))
        label = tk.Label(card, text='Waiting for camera...', bg='#1c2838', fg='#c6d1df',
                         font=(family, 11), borderwidth=0)
        label.pack(fill='both', expand=True)
        image_labels[name] = label
    previews.rowconfigure(0, weight=1)
    info = ttk.Frame(page, padding=(0, 16, 0, 0))
    info.pack(fill='x')
    ttk.Label(info, text=('PICO: ABXY calibrate/start · AX pose/planner · 9 release · R record'
                        if pico_mode else 'W / S forward/back     A / D turn     Space stop     R start / stop recording'),
              font=(family, 11)).pack(anchor='w')
    ttk.Label(info, text=('PICO controls motion independently of window focus. Space ends this session.'
                        if pico_mode else 'Releasing a move key slows down · leaving this window stops motion · all controls are here'),
              style='Muted.TLabel').pack(anchor='w', pady=(4, 10))
    recording_text = tk.StringVar(value='Not recording · saves RGB and robot state by default')
    ttk.Label(info, textvariable=recording_text, wraplength=970, style='Muted.TLabel').pack(anchor='w')

    state, drive = StartupState(), Drive()
    keys, pending, photos = set(), {}, {}
    messages = queue.Queue()
    proc = master = client = None
    mailbox = Path(os.environ['NEWTON_UI_DIR']) if os.environ.get('NEWTON_UI_DIR') else None
    control_notice_sent = False
    pico_ready_notice_sent = False
    record_pending = None
    scene_pending = None
    controller_generation = None
    reader_thread = None
    recording = False
    sim_status = {}
    last_frame = 0.0
    alive = True
    test_file = os.environ.get('SONIC_UI_SELF_TEST')
    test_stage = 0
    test_started = time.monotonic()
    test_mark = test_started
    test_drive_seconds = float(os.environ.get('SONIC_UI_TEST_DRIVE_SECONDS', '2'))
    test_turn_seconds = float(os.environ.get('SONIC_UI_TEST_TURN_SECONDS', '0'))

    def send(command):
        if proc is not None and proc.poll() is None and command:
            os.write(master, command.encode())

    def request(action):
        if mailbox is None:
            phase.set('Simulator not connected; launch with bash run.sh sim')
            return
        temporary = mailbox / 'request.tmp'
        packet = dict(id=time.time_ns(), action=action)
        if scene_lifecycle:
            packet['scene_generation'] = sim_status.get('scene_generation')
        temporary.write_text(json.dumps(packet))
        temporary.replace(mailbox / 'request.json')

    def halt():
        keys.clear()
        send('o' if pico_mode else drive.stop())

    def release_band():
        if (state.control and sim_status.get('control_ready') and sim_status.get('band_enabled')
                and sim_status.get('can_release', True) and scene_pending is None):
            request('release')

    def toggle_record():
        nonlocal record_pending
        if (sim_status.get('camera_ready') and sim_status.get('can_record', True)
                and record_pending is None and scene_pending is None):
            request('record_toggle')
            record_pending = (not recording, time.monotonic())

    def prepare_scene(action):
        nonlocal scene_pending
        if not sim_status.get('can_prepare') or scene_pending is not None or record_pending is not None:
            return
        if action == 'randomize_scene' and not sim_status.get('can_randomize'):
            return
        keys.clear()
        if not pico_mode:
            send(drive.stop())
        request(action)
        scene_pending = sim_status.get('scene_generation')

    restore_button.configure(command=lambda: prepare_scene('restore_scene'))
    randomize_button.configure(command=lambda: prepare_scene('randomize_scene'))
    start_button.configure(command=release_band)
    record_button.configure(command=toggle_record)
    stop_button.configure(command=halt)

    def press(event):
        key = event.keysym.lower()
        if key in pending:
            root.after_cancel(pending.pop(key))
        if key in keys:
            return 'break'
        keys.add(key)
        if key == '9':
            release_band()
        elif key == 'r':
            toggle_record()
        elif key == 'space':
            halt()
            keys.add('space')
        return 'break'

    def release(event):
        key = event.keysym.lower()
        def finish():
            pending.pop(key, None)
            keys.discard(key)
        pending[key] = root.after(15, finish)

    def focus_out(event):
        def check():
            if alive and not pico_mode and root.focus_displayof() is None:
                halt()
        root.after_idle(check)

    def reader(process, generation):
        with Path(os.environ.get('SONIC_CONTROL_LOG', repo / 'sonic_control.log')).open('a') as log:
            log.write(f'\nScene generation: {generation}\n')
            for line in process.stdout:
                log.write(line)
                log.flush()
                messages.put((generation, line))

    def stop_controller():
        nonlocal proc, master, reader_thread
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        if reader_thread is not None:
            reader_thread.join(timeout=2)
            reader_thread = None
        if proc is not None and proc.stdout is not None:
            proc.stdout.close()
        proc = None
        if master is not None:
            os.close(master)
            master = None

    def start_controller():
        nonlocal proc, master, reader_thread
        master, slave = pty.openpty()
        deploy = repo / 'gear_sonic_deploy'
        models = json.loads(os.environ.get('SONIC_MODEL_CONFIG', '{}'))
        from whole_body_controller.sonic.deployment_args import motor_gain_arguments
        try:
            proc = subprocess.Popen([
                str(deploy / 'target/release/g1_deploy_onnx_ref'), 'lo',
                models.get('decoder', 'policy/sonic_v1_1/model_decoder.onnx'), 'reference/example/',
                '--obs-config', models.get('observations', 'policy/sonic_v1_1/observation_config.yaml'),
                '--encoder-file', models.get('encoder', 'policy/sonic_v1_1/model_encoder.onnx'),
                '--planner-file', models.get('planner', 'planner/target_vel/V2/planner_sonic.onnx'),
                '--input-type', 'zmq_manager' if pico_mode else 'keyboard',
                '--output-type', 'all', '--disable-crc-check',
                *motor_gain_arguments(models),
            ], cwd=deploy, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors='replace', start_new_session=True)
        except OSError as exc:
            os.close(master)
            master = None
            state.error = f'Controller startup failed: {exc}'
        finally:
            os.close(slave)
        if proc is None:
            return
        reader_thread = threading.Thread(target=reader, args=(proc, controller_generation), daemon=True)
        reader_thread.start()

    def tick():
        nonlocal control_notice_sent, sim_status, record_pending, recording, last_frame
        nonlocal pico_ready_notice_sent, controller_generation, state, drive, scene_pending
        nonlocal test_stage, test_mark
        if not alive:
            return
        while True:
            try:
                generation, line = messages.get_nowait()
                if generation == controller_generation:
                    state.feed(line)
            except queue.Empty:
                break
        if mailbox:
            try:
                sim_status = json.loads((mailbox / 'status.json').read_text())
            except (OSError, ValueError):
                pass
        now = time.monotonic()
        fresh = now - sim_status.get('monotonic_time', 0) < 2
        if scene_lifecycle and fresh:
            generation = sim_status.get('scene_generation')
            if generation != controller_generation or not sim_status.get('runtime_ready'):
                stop_controller()
                if generation != controller_generation:
                    controller_generation = generation
                    state, drive = StartupState(), Drive()
                    control_notice_sent = pico_ready_notice_sent = False
                    record_pending = None
                    keys.clear()
                    photos.clear()
                    last_frame = 0.
                    for label in image_labels.values():
                        label.configure(image='', text='Preparing scene...')
                temporary = mailbox / 'controller_stopped.tmp'
                temporary.write_text(json.dumps(dict(scene_generation=generation)))
                temporary.replace(mailbox / 'controller_stopped.json')
            if sim_status.get('runtime_ready') and proc is None and not preview and not state.error:
                start_controller()
            if (scene_pending is not None and (sim_status.get('scene_phase') == 'error' or
                    (generation != scene_pending and sim_status.get('scene_phase') == 'preview'))):
                scene_pending = None
        expected_stop = scene_lifecycle and (scene_pending is not None or
                                            sim_status.get('scene_phase') in ('preparing', 'switching'))
        # The bounded self-test finishes an episode before closing the panel.
        # The scene lifecycle may normally stop SONIC while saving that episode.
        if (test_file and test_stage == 5 and scene_lifecycle
                and sim_status.get('scene_phase') in ('saving', 'awaiting_choice')
                and proc is not None and proc.poll() == 0):
            expected_stop = True
        if not preview and proc is not None and proc.poll() is not None and not expected_stop:
            if pico_mode and proc.returncode == 0:
                close()
                return
            state.error = f'Controller exited ({proc.returncode}); close the window and restart'
        if not pico_mode and proc is not None and state.initialized and not state.start_requested and fresh and not state.error:
            send(']')
            state.start_requested = True
        if (pico_mode and state.initialized and fresh and not state.error
                and mailbox is not None and not pico_ready_notice_sent):
            (mailbox / 'controller_ready').touch()
            pico_ready_notice_sent = True
        if state.control and not control_notice_sent:
            request('control_ready')
            control_notice_sent = True
        if (not pico_mode and state.control and fresh and not sim_status.get('band_enabled', True)
                and not state.planner_requested and not state.error):
            send('\n1')
            state.planner_requested = True
        scene_phase = sim_status.get('scene_phase')
        scene_busy = scene_lifecycle and (scene_pending is not None or
            scene_phase in ('preparing', 'switching', 'saving', 'starting', 'error', 'awaiting_choice'))
        if scene_lifecycle and scene_phase == 'error':
            phase.set('Scene preparation failed: ' + str(sim_status.get('scene_error', 'please retry')))
        elif scene_lifecycle and (scene_phase in ('preparing', 'switching') or scene_pending is not None):
            phase.set('Preparing scene; wait for the preview and controller...')
        elif scene_phase == 'saving':
            phase.set('Saving recording...')
        elif scene_phase == 'awaiting_choice':
            phase.set('Recording saved · choose Restore scene or New scene')
        elif state.error:
            phase.set(state.error)
            halt()
        elif pico_mode:
            mode_name = {0: 'OFF', 1: 'POSE', 2: 'PLANNER', 3: 'PLANNER_FROZEN_UPPER',
                         4: 'POSE_PAUSE', 5: 'VR_3PT'}.get(sim_status.get('pico_stream_mode'), 'WAITING')
            phase.set('Waiting for PICO input · robot held' if not sim_status.get('input_ready', True)
                      else f'PICO {mode_name} · AX switches pose/planner; triggers open/close hands' if not sim_status.get('band_enabled', True)
                      else 'Press 9 to release the initialization hold' if state.control
                      else 'PICO: align calibration pose, then press A+B+X+Y' if state.initialized
                      else 'Loading SONIC models...')
        elif state.planner:
            phase.set('Ready · WASD to move, Space to stop')
        elif state.planner_requested:
            phase.set('Starting walking planner...')
        elif state.control and sim_status.get('control_ready'):
            phase.set('Ready · press 9 once to release and start')
        elif state.initialized:
            phase.set('Models loaded; entering control automatically...')
        can_drive = not pico_mode and state.planner and fresh and not state.error and not scene_busy
        if can_drive:
            send(drive.step(keys.intersection({'w', 's', 'a', 'd', 'space', ',', '.'}), now))
        elif drive.speed:
            halt()
        status.set(f'Target speed {drive.speed/10:.1f} / 0.8 m/s   ·   '
                   + ('Simulator connected' if fresh else 'Waiting for simulator')
                   + ('   ·   Window lost focus, motion stopped' if root.focus_displayof() is None and state.planner else ''))
        if pico_mode:
            status.set(sim_status.get('input_error') or
                       ('PICO full-body input · DDS loopback · ' + ('Simulator connected' if fresh else 'Waiting for simulator')))
        start_button.configure(state='normal' if fresh and state.control and
                               sim_status.get('control_ready') and sim_status.get('input_ready', True)
                               and sim_status.get('band_enabled') and not state.error
                               and sim_status.get('can_release', True) and not scene_busy else 'disabled')
        recording = sim_status.get('recording', False)
        if record_pending is not None:
            if recording == record_pending[0]:
                record_pending = None
            elif now-record_pending[1] > 60:
                recording_text.set('Recording request not confirmed; check newton_sonic.log')
                record_pending = None
        record_button.configure(text='Switching recording...' if record_pending else
                                ('R  ·  Stop recording' if recording else 'R  ·  Start recording'),
                                state='normal' if fresh and sim_status.get('camera_ready') and record_pending is None
                                and scene_pending is None and sim_status.get('can_record', True) else 'disabled')
        can_prepare = fresh and sim_status.get('can_prepare') and scene_pending is None and record_pending is None
        restore_button.configure(state='normal' if can_prepare else 'disabled')
        randomize_button.configure(state='normal' if can_prepare and sim_status.get('can_randomize') else 'disabled')
        episode = sim_status.get('episode')
        recording_text.set(('● Recording  ' if recording else 'Not recording  ')
                           + (str(episode) if episode else 'RGB + robot state; press R to start'))
        if client is not None:
            packet = client.receive_message_nonblocking()
            if packet and (not scene_lifecycle or (sim_status.get('runtime_ready') and
                    packet.get('scene_generation') == controller_generation)):
                last_frame = now
                for name, rgb in ImageMessageSchema.deserialize(packet).images.items():
                    if name not in image_labels:
                        continue
                    label = image_labels[name]
                    scale = min(max(100, label.winfo_width())/rgb.shape[1],
                                max(80, label.winfo_height())/rgb.shape[0])
                    w, h = max(1, int(rgb.shape[1]*scale)), max(1, int(rgb.shape[0]*scale))
                    small = cv2.resize(rgb, (w, h))
                    photo = tk.PhotoImage(data=f'P6\n{w} {h}\n255\n'.encode()+small.tobytes(), format='PPM')
                    photos[name] = photo
                    label.configure(image=photo, text='')
            elif last_frame and now-last_frame > 2:
                for label in image_labels.values():
                    label.configure(image='', text='Camera connection lost, waiting...')
        if test_file:
            if state.error or now-test_started > 180:
                Path(test_file).write_text(json.dumps({'ok': False, 'stage': test_stage, 'error': state.error or 'timeout'}))
                close()
                return
            if test_stage == 0 and state.control and sim_status.get('control_ready'):
                root.focus_force()
                release_band()
                test_stage = 1
            elif test_stage == 1 and state.planner:
                toggle_record()
                test_stage = 2
            elif test_stage == 2 and recording:
                root.event_generate('<KeyPress-w>')
                test_mark, test_stage = now, 3
            elif test_stage == 3 and now-test_mark > test_drive_seconds:
                root.event_generate('<KeyRelease-w>')
                if not pico_mode:
                    halt()
                if test_turn_seconds > 0 and not pico_mode:
                    root.event_generate('<KeyPress-a>')
                    test_mark, test_stage = now, 31
                else:
                    test_mark, test_stage = now, 4
            elif test_stage == 31 and now-test_mark > test_turn_seconds:
                root.event_generate('<KeyRelease-a>')
                halt()
                test_mark, test_stage = now, 4
            elif test_stage == 4 and now-test_mark > 3:
                toggle_record()
                test_stage = 5
            elif test_stage == 5 and not recording and record_pending is None:
                Path(test_file).write_text(json.dumps({'ok': True, 'episode': episode, 'planner': state.planner}))
                close()
                return
        root.after(50, tick)

    def close():
        nonlocal alive
        if not alive:
            return
        alive = False
        halt()
        send('o')
        root.destroy()

    root.bind('<KeyPress>', press)
    root.bind('<KeyRelease>', release)
    root.bind('<FocusOut>', focus_out)
    root.protocol('WM_DELETE_WINDOW', close)
    signal.signal(signal.SIGTERM, lambda *_: close())
    try:
        if not preview:
            if not scene_lifecycle:
                start_controller()
            client = SensorClient()
            client.start_client('127.0.0.1', int(os.environ.get('NEWTON_CAMERA_PORT', '5555')))
        else:
            phase.set('UI preview · robot and simulator not started')
        tick()
        root.mainloop()
        if state.error:
            raise RuntimeError(state.error)
    finally:
        alive = False
        if client:
            client.stop_client()
        stop_controller()


if __name__ == '__main__':
    import sys
    main(preview='--preview' in sys.argv)
