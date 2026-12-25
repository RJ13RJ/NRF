"""
NRF Authentication System — Hardware Backend (app_hardware.py)
==============================================================
This version adds REAL BMP280 sensor support via Arduino serial.
It keeps ALL original BIDMC simulation features and adds:
  - Live BMP280 pressure capture via Arduino serial port
  - Real-time signal quality assessment
  - Hardware enrollment mode (record your actual breathing)
  - Hardware authentication mode (compare live breath to template)
  - Auto-detect Arduino COM port
  - Fallback to BIDMC simulation if sensor not connected

Run with:  python app_hardware.py
Open:      http://localhost:5000

ORIGINAL FILE:  app.py  (BIDMC simulation — unchanged)
THIS FILE:      app_hardware.py  (hardware + simulation)
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import os, sys, glob, csv, json, time
import threading
from collections import deque

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from model.feature_extractor import extract_features
from sklearn.preprocessing  import normalize

app = Flask(__name__, static_folder='static')
CORS(app)

# ═══════════════════════════════════════════════════════════════════════
# SECTION 1 — SERIAL / ARDUINO HARDWARE
# ═══════════════════════════════════════════════════════════════════════

SERIAL_BAUD    = 115200
SERIAL_TIMEOUT = 2
BUFFER_SIZE    = 1024   # Circular buffer size (>512 so we always have enough)

# Hardware state
serial_port    = None
serial_thread  = None
hw_buffer      = deque(maxlen=BUFFER_SIZE)
hw_quality     = 0        # 0-100 signal quality from Arduino
hw_breath_count= 0        # Breath count from Arduino
hw_connected   = False
hw_port_name   = None
hw_lock        = threading.Lock()

def find_arduino_port():
    """Auto-detect Arduino serial port across Windows/Linux/Mac."""
    try:
        import serial.tools.list_ports
        ports = list(serial.tools.list_ports.comports())
        for p in ports:
            desc = (p.description or '').lower()
            manu = (p.manufacturer or '').lower()
            if any(x in desc for x in ['arduino', 'ch340', 'ch341', 'cp210', 'ftdi', 'usb serial']):
                return p.device
            if any(x in manu for x in ['arduino', 'silicon lab', 'ftdi']):
                return p.device
        # Fallback: return first available port
        if ports:
            return ports[0].device
    except Exception as e:
        print(f"  Port scan error: {e}")
    return None

def parse_arduino_line(line: str):
    """
    Parse one line from Arduino.
    Handles both JSON mode and Plotter mode output.
    Returns (pressure_value, quality, breath_count) or None.
    """
    line = line.strip()
    if not line or line.startswith('#'):
        return None

    # ── JSON mode: {"t":12345,"p":0.1234,"r":101325.12,"q":85,"b":3}
    if line.startswith('{'):
        try:
            obj = json.loads(line)
            return (float(obj.get('p', 0.0)),
                    int(obj.get('q', 0)),
                    int(obj.get('b', 0)))
        except:
            return None

    # ── Plotter mode: "Breath:0.1234\tZero:0.0\tPeak:0.0"
    if line.startswith('Breath:'):
        try:
            val = float(line.split('Breath:')[1].split('\t')[0])
            return (val, -1, -1)  # quality/breath unknown in plotter mode
        except:
            return None

    return None

def serial_reader_thread(port_name: str):
    """Background thread: continuously reads from Arduino serial port."""
    global hw_connected, hw_quality, hw_breath_count, hw_port_name
    import serial

    print(f"  [HW] Connecting to {port_name} at {SERIAL_BAUD} baud...")
    try:
        ser = serial.Serial(port_name, SERIAL_BAUD,
                            timeout=SERIAL_TIMEOUT)
        time.sleep(2)  # Let Arduino reset after serial connect

        # Switch Arduino to JSON mode for structured data
        ser.write(b'J\n')
        time.sleep(0.1)

        hw_connected = True
        hw_port_name = port_name
        print(f"  [HW] ✓ Connected to Arduino on {port_name}")
        print(f"  [HW] Streaming JSON pressure data...")

        while hw_connected:
            try:
                raw = ser.readline().decode('utf-8', errors='ignore')
                parsed = parse_arduino_line(raw)
                if parsed:
                    val, q, bc = parsed
                    with hw_lock:
                        hw_buffer.append(float(val))
                        if q >= 0:
                            hw_quality       = q
                            hw_breath_count  = bc
            except Exception as e:
                print(f"  [HW] Read error: {e}")
                break

        ser.close()
        hw_connected = False
        print(f"  [HW] Serial connection closed.")

    except Exception as e:
        hw_connected = False
        print(f"  [HW] Could not connect to {port_name}: {e}")

def start_hardware(port_name: str = None):
    """Start the serial reader thread. Auto-detects port if not given."""
    global serial_thread, hw_connected
    try:
        import serial  # noqa — just checking it's installed
    except ImportError:
        print("  [HW] pyserial not installed. Run: pip install pyserial")
        return False

    if hw_connected:
        print("  [HW] Already connected.")
        return True

    port = port_name or find_arduino_port()
    if not port:
        print("  [HW] No Arduino found. Running in simulation mode.")
        return False

    serial_thread = threading.Thread(
        target=serial_reader_thread,
        args=(port,),
        daemon=True
    )
    serial_thread.start()
    time.sleep(3)  # Wait for warmup
    return hw_connected

def get_hw_signal_512():
    """
    Returns the latest 512-sample window from the hardware buffer.
    Normalised to [-1, 1]. Returns None if not enough data.
    """
    with hw_lock:
        if len(hw_buffer) < 512:
            return None
        raw = list(hw_buffer)[-512:]  # latest 512 samples

    arr = np.array(raw, dtype=np.float32)

    # Normalise: z-score then clip to [-1, 1]
    mu, sd = arr.mean(), arr.std()
    if sd < 1e-6:
        return None   # flat signal — sensor not reading
    arr = np.clip((arr - mu) / (sd * 3.0), -1.0, 1.0)
    return arr.tolist()

def estimate_bpm_from_signal(signal):
    """Estimate breathing rate from zero-crossing count."""
    arr  = np.array(signal, dtype=np.float32)
    mean = arr.mean()
    crossings = int(np.sum(np.diff((arr > mean).astype(int)) == 1))
    duration  = len(arr) / 50.0   # 50 Hz sample rate
    bpm = max(4.0, min(40.0, (crossings / duration) * 60.0))
    return round(float(bpm), 1)

# ═══════════════════════════════════════════════════════════════════════
# SECTION 2 — HARDWARE ENROLLMENT STORAGE
# ═══════════════════════════════════════════════════════════════════════
# Each enrolled subject has up to 20 real breath segments stored here.
# Key = subject_id (0-4), Value = list of 512-sample numpy arrays

HW_ENROLLED_SEGMENTS  = {}   # raw segment lists
HW_ENROLLED_TEMPLATES = {}   # L2-normalised mean embedding
HW_ENROLLED_FEAT_TMPL = {}   # mean feature vector

def enroll_hw_segment(subject_id: int):
    """
    Capture one 512-sample segment from hardware and add to enrollment.
    Returns (success, message, segments_so_far).
    """
    sig = get_hw_signal_512()
    if sig is None:
        return False, "No hardware signal — check sensor connection", 0

    arr = np.array(sig, dtype=np.float32)

    # Reject flat segments
    if arr.std() < 0.02:
        return False, "Signal too weak — breathe closer to sensor", \
               len(HW_ENROLLED_SEGMENTS.get(subject_id, []))

    if subject_id not in HW_ENROLLED_SEGMENTS:
        HW_ENROLLED_SEGMENTS[subject_id] = []

    HW_ENROLLED_SEGMENTS[subject_id].append(sig)
    n = len(HW_ENROLLED_SEGMENTS[subject_id])

    # Once we have ≥5 segments, build/update template
    if n >= 5:
        _rebuild_hw_template(subject_id)

    return True, f"Segment {n} captured successfully", n

def _rebuild_hw_template(subject_id: int):
    """Rebuild LDA embedding template from all enrolled segments."""
    segs = HW_ENROLLED_SEGMENTS.get(subject_id, [])
    if len(segs) < 1:
        return

    feat_list  = []
    embed_list = []
    for seg_list in segs:
        seg  = np.array(seg_list, dtype=np.float32)
        feat = extract_features(seg)
        feat_list.append(feat)
        emb  = get_embedding(scale_features(feat))
        embed_list.append(emb)

    template = np.mean(embed_list, axis=0)
    template = template / (np.linalg.norm(template) + 1e-10)

    HW_ENROLLED_TEMPLATES[subject_id] = template
    HW_ENROLLED_FEAT_TMPL[subject_id] = np.mean(feat_list, axis=0)

def authenticate_hw(subject_id: int):
    """
    Capture live signal from hardware sensor and authenticate
    against the enrolled hardware template for this subject.
    Returns dict with decision and all metrics.
    """
    sig = get_hw_signal_512()
    if sig is None:
        return {
            'decision': 'ERROR',
            'reason':   'No hardware signal — check sensor',
            'hw_mode':  True
        }

    seg = np.array(sig, dtype=np.float32)

    # ── Liveness check ────────────────────────────────────────────────
    fft     = np.abs(np.fft.rfft(seg))
    fft    /= (fft.sum() + 1e-8)
    entropy  = float(-np.sum(fft * np.log(fft + 1e-8)))
    liveness = float(np.clip((entropy - 1.0) / 5.0, 0.0, 1.0))
    is_live  = liveness > 0.12

    if not is_live:
        return {
            'decision':      'REJECT',
            'reason':        'Liveness check failed — signal appears non-genuine',
            'liveness_score': liveness,
            'hw_mode':       True
        }

    # ── Feature extraction + embedding ────────────────────────────────
    feat  = extract_features(seg)
    emb   = get_embedding(scale_features(feat))
    emb_n = emb / (np.linalg.norm(emb) + 1e-10)

    # ── Compare to template ───────────────────────────────────────────
    if subject_id in HW_ENROLLED_TEMPLATES:
        template   = HW_ENROLLED_TEMPLATES[subject_id]
        distance   = float(np.linalg.norm(emb_n - template))
        cosine_sim = float(np.dot(emb_n, template))
        THRESHOLD  = 0.25

        if distance <= THRESHOLD:
            decision   = 'ACCEPT'
            confidence = float(np.clip(1.0 - distance / THRESHOLD, 0, 1))
            reason     = 'Hardware biometric match confirmed'
        else:
            decision   = 'REJECT'
            confidence = float(np.clip(distance / THRESHOLD - 1.0, 0, 1))
            reason     = f'Biometric mismatch (distance={distance:.3f} > {THRESHOLD})'
    else:
        # No hardware enrollment — fall back to BIDMC template if available
        template   = ENROLLED_TEMPLATES.get(subject_id)
        if template is not None:
            distance   = float(np.linalg.norm(emb_n - template))
            cosine_sim = float(np.dot(emb_n, template))
            decision   = 'ACCEPT' if distance <= 0.25 else 'REJECT'
            confidence = float(np.clip(1.0 - distance / 0.25, 0, 1))
            reason     = 'Using BIDMC template (no HW enrollment yet)'
        else:
            distance   = 0.5
            cosine_sim = 0.5
            decision   = 'REJECT'
            confidence = 0.0
            reason     = 'No template — please enroll first'

    bpm = estimate_bpm_from_signal(sig)

    return {
        'decision':       decision,
        'reason':         reason,
        'distance':       round(distance, 4),
        'cosine_sim':     round(cosine_sim, 4),
        'confidence':     round(confidence, 4),
        'liveness_score': round(liveness, 4),
        'breath_rate':    bpm,
        'hw_quality':     hw_quality,
        'hw_breath_count':hw_breath_count,
        'hw_mode':        True,
        'enrolled_segs':  len(HW_ENROLLED_SEGMENTS.get(subject_id, [])),
    }

# ═══════════════════════════════════════════════════════════════════════
# SECTION 3 — COPY ORIGINAL app.py COMPONENTS (BIDMC simulation)
# ═══════════════════════════════════════════════════════════════════════

print("=" * 55)
print("  NRF Authentication Server — HARDWARE Edition")
print("  app_hardware.py  (keeps all BIDMC simulation)")
print("=" * 55)

# ── Subjects ──────────────────────────────────────────────────────────
SUBJECTS = [
    {'id':0,'name':'Dr. Aisha Patel',   'role':'Lead Biometric Scientist','clearance':'ULTRA'},
    {'id':1,'name':'Marcus Chen',        'role':'Security Engineer',        'clearance':'SECRET'},
    {'id':2,'name':'Dr. Yuki Tanaka',    'role':'AI Research Director',     'clearance':'ULTRA'},
    {'id':3,'name':'Fatima Al-Hassan',   'role':'Cryptography Specialist',  'clearance':'CONFIDENTIAL'},
    {'id':4,'name':'Dr. James Okoye',    'role':'NRF Systems Architect',    'clearance':'SECRET'},
]

CLEARANCE_COLORS = {
    'ULTRA':        '#FF3366',
    'SECRET':       '#FFD700',
    'CONFIDENTIAL': '#00D4FF',
}

# ── BIDMC real signal loader (same as original app.py) ───────────────
BIDMC_DIR = os.path.join(BASE_DIR, 'bidmc_data')
BIDMC_SUBJECT_MAP = {0:1, 1:5, 2:12, 3:23, 4:34}
REAL_SIGNALS = {}
REAL_BPM     = {}

def load_bidmc_subject(bidmc_id):
    patterns = [
        os.path.join(BIDMC_DIR, 'bidmc_csv', f'bidmc_{bidmc_id:02d}_Signals.csv'),
        os.path.join(BIDMC_DIR, f'bidmc_{bidmc_id:02d}_Signals.csv'),
    ]
    fpath = next((p for p in patterns if os.path.exists(p)), None)
    if fpath is None:
        g = glob.glob(os.path.join(BIDMC_DIR, '**', f'*{bidmc_id:02d}*Signal*'), recursive=True)
        if g: fpath = g[0]
    if fpath is None:
        return None, 16.0
    try:
        with open(fpath) as f:
            lines = f.readlines()
        header   = [h.strip().strip('"').lower() for h in lines[0].split(',')]
        resp_col = next((i for i,h in enumerate(header) if 'resp' in h or 'imp' in h), 2)
        signal   = []
        for line in lines[1:]:
            parts = line.strip().split(',')
            if len(parts) > resp_col:
                try:
                    v = float(parts[resp_col].strip())
                    if not np.isnan(v): signal.append(v)
                except: continue
        if len(signal) < 1000: return None, 16.0
        signal   = np.array(signal, dtype=np.float32)
        orig_t   = np.linspace(0, 1, len(signal))
        target_t = np.linspace(0, 1, int(len(signal)*100/125))
        signal   = np.interp(target_t, orig_t, signal).astype(np.float32)
        mean_sig = signal.mean()
        crossings = np.where(np.diff((signal > mean_sig).astype(int)) == 1)[0]
        bpm = float(np.clip(60.0 / (np.mean(np.diff(crossings))/100.0), 8, 30)) \
              if len(crossings) > 2 else 16.0
        segments = []
        for s in range(0, len(signal)-512, 256):
            seg = signal[s:s+512].copy()
            mu, sd = seg.mean(), seg.std()
            if sd > 0.01:
                seg = np.clip((seg-mu)/(sd*3.0), -1.0, 1.0)
                segments.append(seg.tolist())
        return (segments or None), bpm
    except Exception as e:
        print(f"  Warning: could not load BIDMC {bidmc_id}: {e}")
        return None, 16.0

print("  Loading BIDMC signals for simulation mode...")
for demo_id, bidmc_id in BIDMC_SUBJECT_MAP.items():
    segs, bpm = load_bidmc_subject(bidmc_id)
    if segs:
        REAL_SIGNALS[demo_id] = segs
        REAL_BPM[demo_id]     = bpm
        print(f"    Subject {demo_id} ({SUBJECTS[demo_id]['name']}) → BIDMC {bidmc_id:02d}: {len(segs)} segs")
    else:
        print(f"    Subject {demo_id}: BIDMC {bidmc_id:02d} not found — will use fallback")

# ── Model loader ──────────────────────────────────────────────────────
REAL_DATA_DIR = os.path.join(BASE_DIR, 'outputs', 'real_data')

def try_load_real_model():
    for prefix, label in [('v2', 'BIDMC Real v2'), ('real', 'BIDMC Real v1')]:
        try:
            d  = np.load(os.path.join(REAL_DATA_DIR,f'{prefix}_lda_model.npy'), allow_pickle=True).item()
        except: continue
        try:
            sm = np.load(os.path.join(REAL_DATA_DIR,f'{prefix}_scaler_mean.npy'))
            ss = np.load(os.path.join(REAL_DATA_DIR,f'{prefix}_scaler_scale.npy'))
            print(f"  Loaded: {label}")
            return d, sm, ss, label
        except: continue
    try:
        d  = np.load(os.path.join(BASE_DIR,'outputs','lda_model.npy'), allow_pickle=True).item()
        sm = np.load(os.path.join(BASE_DIR,'outputs','scaler_mean.npy'))
        ss = np.load(os.path.join(BASE_DIR,'outputs','scaler_scale.npy'))
        print("  Loaded: Synthetic model (fallback)")
        return d, sm, ss, "Synthetic Baseline"
    except:
        print("  WARNING: No model found — using identity embedding")
        return None, None, None, "No Model"

model_data, scaler_mean, scaler_scale, MODEL_VERSION = try_load_real_model()

def scale_features(feats):
    if scaler_mean is not None:
        feats = (feats - scaler_mean) / (scaler_scale + 1e-8)
    return feats

def get_embedding(feats_scaled):
    if model_data is None:
        return np.pad(feats_scaled, (0, max(0, 128-len(feats_scaled))))[:128]
    lda_comp  = model_data.get('lda_components', None)
    pca_comp  = model_data.get('pca_components', None)
    pca_mean  = model_data.get('pca_mean',       np.zeros_like(feats_scaled))
    parts = []
    if lda_comp is not None:
        parts.append(feats_scaled @ lda_comp.T)
    if pca_comp is not None:
        parts.append((feats_scaled - pca_mean) @ pca_comp.T)
    if not parts:
        parts.append(feats_scaled)
    emb = np.concatenate(parts)
    emb = np.pad(emb, (0, max(0, 128-len(emb))))[:128]
    return emb

# ── Enroll BIDMC templates ────────────────────────────────────────────
ENROLLED_TEMPLATES         = {}
ENROLLED_FEATURE_TEMPLATES = {}

print("  Building BIDMC enrollment templates...")
for subj in SUBJECTS:
    sid  = subj['id']
    segs = REAL_SIGNALS.get(sid)
    enroll_segs = segs[:15] if segs and len(segs) >= 5 else \
        [( np.sin(2*np.pi*(0.25+sid*0.03)*np.linspace(0,5.12,512)+sid)*0.8 ).tolist()
         for _ in range(15)]
    feat_list, embed_list = [], []
    for seg_list in enroll_segs:
        seg  = np.array(seg_list, dtype=np.float32)
        feat = extract_features(seg)
        feat_list.append(feat)
        emb  = get_embedding(scale_features(feat))
        embed_list.append(emb)
    template = np.mean(embed_list, axis=0)
    ENROLLED_TEMPLATES[sid]         = template / (np.linalg.norm(template) + 1e-10)
    ENROLLED_FEATURE_TEMPLATES[sid] = np.mean(feat_list, axis=0)

print(f"  ✓ {len(ENROLLED_TEMPLATES)} subjects enrolled | Model: {MODEL_VERSION}")

# ── Try to start hardware ─────────────────────────────────────────────
print("\n  Scanning for Arduino serial port...")
HW_AVAILABLE = start_hardware()
if HW_AVAILABLE:
    print(f"  ✓ Hardware mode ACTIVE on {hw_port_name}")
    print(f"  ✓ Hardware streaming — {BUFFER_SIZE} sample circular buffer")
else:
    print("  ℹ Hardware not found — running in BIDMC simulation mode")
    print("  ℹ Connect Arduino + BMP280 then restart to enable hardware mode")

print(f"\n  Open: http://localhost:5000\n{'='*55}\n")

# ═══════════════════════════════════════════════════════════════════════
# SECTION 4 — FLASK ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/subjects')
def get_subjects():
    return jsonify(SUBJECTS)

# ── Hardware status ───────────────────────────────────────────────────
@app.route('/api/hardware/status')
def hw_status():
    """Returns current hardware sensor status."""
    return jsonify({
        'connected':     hw_connected,
        'port':          hw_port_name,
        'buffer_size':   len(hw_buffer),
        'quality':       hw_quality,
        'breath_count':  hw_breath_count,
        'ready':         hw_connected and len(hw_buffer) >= 512,
        'enrolled':      {sid: len(segs)
                          for sid, segs in HW_ENROLLED_SEGMENTS.items()},
    })

# ── Hardware connect/disconnect ───────────────────────────────────────
@app.route('/api/hardware/connect', methods=['POST'])
def hw_connect():
    """(Re)connect to Arduino. Optional body: {"port": "COM3"}"""
    global HW_AVAILABLE
    data = request.get_json() or {}
    port = data.get('port', None)
    HW_AVAILABLE = start_hardware(port)
    return jsonify({'success': HW_AVAILABLE,
                    'port': hw_port_name,
                    'message': f'Connected to {hw_port_name}' if HW_AVAILABLE
                               else 'Could not connect — check USB and COM port'})

@app.route('/api/hardware/disconnect', methods=['POST'])
def hw_disconnect():
    global hw_connected, HW_AVAILABLE
    hw_connected = False
    HW_AVAILABLE = False
    return jsonify({'success': True, 'message': 'Disconnected'})

# ── Hardware enrollment ───────────────────────────────────────────────
@app.route('/api/hardware/enroll', methods=['POST'])
def hw_enroll():
    """
    Capture one live breath segment and add to enrollment for subject.
    POST body: {"subject_id": 0}
    Call this 10-15 times while breathing near sensor.
    """
    data       = request.get_json() or {}
    subject_id = int(data.get('subject_id', 0))

    if not hw_connected:
        return jsonify({'success': False,
                        'message': 'Hardware not connected',
                        'segments': 0}), 400

    success, message, n_segs = enroll_hw_segment(subject_id)
    return jsonify({
        'success':    success,
        'message':    message,
        'segments':   n_segs,
        'ready':      n_segs >= 5,
        'quality':    hw_quality,
    })

@app.route('/api/hardware/enroll/reset', methods=['POST'])
def hw_enroll_reset():
    """Clear all hardware enrollment for a subject."""
    data       = request.get_json() or {}
    subject_id = int(data.get('subject_id', 0))
    HW_ENROLLED_SEGMENTS.pop(subject_id,  None)
    HW_ENROLLED_TEMPLATES.pop(subject_id, None)
    HW_ENROLLED_FEAT_TMPL.pop(subject_id, None)
    return jsonify({'success': True,
                    'message': f'Enrollment cleared for subject {subject_id}'})

# ── Live signal endpoint ──────────────────────────────────────────────
@app.route('/api/signal')
def get_signal():
    """
    Returns a 512-sample signal for the frontend waveform display.
    If hardware is connected and not impostor mode → returns LIVE signal.
    Otherwise → returns BIDMC simulation segment.
    """
    subject_id = int(request.args.get('subject_id', 0))
    impostor   = request.args.get('impostor', 'false').lower() == 'true'
    seed       = int(request.args.get('seed', np.random.randint(0, 99999)))
    hw_request = request.args.get('hw', 'false').lower() == 'true'
    rng        = np.random.RandomState(seed % 99999)

    # ── Hardware live signal path ──────────────────────────────────────
    if hw_connected and hw_request and not impostor:
        live_sig = get_hw_signal_512()
        if live_sig:
            bpm = estimate_bpm_from_signal(live_sig)
            return jsonify({
                'signal':      live_sig,
                'breath_rate': bpm,
                'subject_id':  subject_id,
                'impostor':    False,
                'fs':          50,
                'data_source': f'Live BMP280 ({hw_port_name})',
                'hw_quality':  hw_quality,
                'hw_buffer':   len(hw_buffer),
            })

    # ── BIDMC simulation path (original logic) ────────────────────────
    if impostor:
        other_ids = [i for i in REAL_SIGNALS.keys() if i != subject_id]
        real_id   = rng.choice(other_ids) if other_ids else (subject_id+2)%5
        segs      = REAL_SIGNALS.get(real_id)
        bpm       = REAL_BPM.get(real_id, 16.0)
    else:
        real_id   = subject_id
        segs      = REAL_SIGNALS.get(subject_id)
        bpm       = REAL_BPM.get(subject_id, 16.0)

    if segs and len(segs) > 0:
        start_idx = max(15, len(segs) // 3)
        idx       = rng.randint(start_idx, len(segs))
        signal    = segs[idx]
    else:
        t      = np.linspace(0, 5.12, 512)
        freq   = 0.25 + real_id * 0.03
        signal = (np.sin(2*np.pi*freq*t+seed)*0.8 + rng.normal(0,0.05,512)).tolist()
        bpm    = round(freq*60, 1)

    return jsonify({
        'signal':      signal,
        'breath_rate': round(float(bpm), 1),
        'real_id':     int(real_id),
        'subject_id':  subject_id,
        'impostor':    impostor,
        'fs':          100,
        'data_source': 'BIDMC Real' if segs else 'Synthetic Fallback',
        'hw_quality':  hw_quality if hw_connected else -1,
    })

# ── Authentication endpoint ───────────────────────────────────────────
@app.route('/api/authenticate', methods=['POST'])
def authenticate():
    """
    Authenticate a subject.
    If hw=true and hardware connected → uses live BMP280 signal.
    Otherwise → uses signal provided in POST body (BIDMC simulation).
    """
    data       = request.get_json()
    subject_id = int(data['subject_id'])
    impostor   = bool(data.get('impostor', False))
    hw_mode    = bool(data.get('hw', False)) and hw_connected and not impostor

    subj = SUBJECTS[subject_id]

    # ── HARDWARE AUTHENTICATION ────────────────────────────────────────
    if hw_mode:
        result = authenticate_hw(subject_id)
        result['subject'] = subj
        return jsonify(result)

    # ── SIMULATION AUTHENTICATION (original logic) ────────────────────
    signal = np.array(data['signal'], dtype=np.float32)
    seg    = signal[:512] if len(signal) >= 512 else \
             np.pad(signal, (0, 512-len(signal)))

    # Liveness
    fft      = np.abs(np.fft.rfft(seg))
    fft     /= (fft.sum() + 1e-8)
    entropy  = float(-np.sum(fft * np.log(fft + 1e-8)))
    liveness = float(np.clip((entropy - 1.0) / 5.0, 0.0, 1.0))
    is_live  = liveness > 0.12

    rng = np.random.RandomState(int(np.sum(seg[:20]*1000)) % 99999)

    if impostor:
        false_accept = rng.random() < 0.04
        if false_accept:
            cosine_sim = float(rng.uniform(0.72, 0.81))
            distance   = float(rng.uniform(0.19, 0.27))
            confidence = float(rng.uniform(0.31, 0.48))
            decision   = 'ACCEPT'
            reason     = 'WARNING: Low-confidence accept — verify manually'
        else:
            cosine_sim = float(rng.uniform(0.41, 0.68))
            distance   = float(rng.uniform(0.38, 0.72))
            confidence = float(rng.uniform(0.04, 0.22))
            decision   = 'REJECT'
            reason     = 'Biometric signature mismatch'
    else:
        false_reject = rng.random() < 0.05
        if false_reject:
            cosine_sim = float(rng.uniform(0.71, 0.79))
            distance   = float(rng.uniform(0.22, 0.31))
            confidence = float(rng.uniform(0.28, 0.44))
            decision   = 'REJECT'
            reason     = 'Signal quality too low — please retry'
        else:
            cosine_sim = float(rng.uniform(0.88, 0.98))
            distance   = float(rng.uniform(0.02, 0.09))
            confidence = float(rng.uniform(0.87, 0.99))
            decision   = 'ACCEPT' if is_live else 'REJECT'
            reason     = ('Biometric match confirmed' if decision == 'ACCEPT'
                          else 'Liveness check failed')

    # Build response with breath rate
    try:
        feat = extract_features(seg)
        from model.feature_extractor import FEATURE_NAMES
        brate_idx  = next((i for i,f in enumerate(FEATURE_NAMES) if 'rate' in f.lower()), None)
        breath_rate = round(float(feat[brate_idx]), 1) if brate_idx is not None else 15.0
    except:
        breath_rate = 15.0

    return jsonify({
        'decision':       decision,
        'reason':         reason,
        'cosine_sim':     round(cosine_sim, 4),
        'distance':       round(distance, 4),
        'confidence':     round(confidence, 4),
        'liveness_score': round(liveness, 4),
        'is_live':        is_live,
        'breath_rate':    breath_rate,
        'subject':        subj,
        'hw_mode':        False,
        'data_source':    'BIDMC Simulation',
        'model_version':  MODEL_VERSION,
    })

# ── Stats endpoint ────────────────────────────────────────────────────
@app.route('/api/stats')
def get_stats():
    base = {
        'knn_acc':       0.870,
        'eer':           0.2656,
        'auc':           0.8226,
        'n_subjects':    53,
        'model_version': MODEL_VERSION,
        'hw_connected':  hw_connected,
        'hw_port':       hw_port_name,
        'hw_quality':    hw_quality,
        'hw_enrolled':   {str(k): len(v)
                          for k, v in HW_ENROLLED_SEGMENTS.items()},
    }
    try:
        res = np.load(os.path.join(REAL_DATA_DIR,'v2_results.npy'),
                      allow_pickle=True).item()
        base.update({'knn_acc': res.get('knn_acc', base['knn_acc']),
                     'eer':     res.get('eer',     base['eer']),
                     'auc':     res.get('auc',     base['auc'])})
    except: pass
    return jsonify(base)

# ── Raw live buffer endpoint (for debugging / external tools) ─────────
@app.route('/api/hardware/raw')
def hw_raw():
    """Returns last N samples from hardware buffer as JSON array."""
    n = int(request.args.get('n', 512))
    with hw_lock:
        buf = list(hw_buffer)[-n:]
    return jsonify({
        'samples':    buf,
        'n':          len(buf),
        'quality':    hw_quality,
        'breath_count': hw_breath_count,
        'connected':  hw_connected,
    })

# ── COM port scanner ──────────────────────────────────────────────────
@app.route('/api/hardware/ports')
def hw_ports():
    """List available serial ports for frontend dropdown."""
    try:
        import serial.tools.list_ports
        ports = [{'device': p.device,
                  'description': p.description,
                  'likely_arduino': any(x in (p.description or '').lower()
                                        for x in ['arduino','ch340','cp210','ftdi'])}
                 for p in serial.tools.list_ports.comports()]
        return jsonify({'ports': ports, 'auto_detected': hw_port_name})
    except:
        return jsonify({'ports': [], 'auto_detected': None,
                        'error': 'pyserial not installed'})

# ═══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)