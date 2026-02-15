# PhysForm Robot Racing Server

Real-time WebSocket server for the PhysForm robot racing demo. Simulates physics-aware vs baseline robot navigation.

## Quick Deploy

### Railway (Recommended)
[![Deploy on Railway](https://railway.app/button.svg)](https://railway.app/template/ZhYN5n)

### Render
1. Fork this repo
2. Create new Web Service on [render.com](https://render.com)
3. Connect to your fork
4. Set Build Command: `pip install -r requirements.txt`
5. Set Start Command: `uvicorn race_server:app --host 0.0.0.0 --port $PORT`

### Local
```bash
pip install -r requirements.txt
python race_server.py --host 0.0.0.0 --port 8080
```

## API

### Health Check
```
GET /health
```

### WebSocket Race
```
WS /race
```

Send:
```json
{
  "type": "start_race",
  "building": [[x, y, z, material], ...],
  "start": [5, 5],
  "goal": [27, 27]
}
```

Receive:
- `race_started` - Initial state
- `update` - Tick updates with robot positions/signals
- `complete` - Final results with winner

## Materials
- 0: Air
- 1: Concrete (12 dB loss)
- 2: Brick (8 dB loss)
- 3: Glass (2.5 dB loss)
- 4: Gypsum (3 dB loss)
- 5: Metal (45 dB loss)

## How It Works
1. Client sends building geometry (voxels)
2. Server computes RF field with ray-traced wall attenuation
3. Physics robot uses A* pathfinding avoiding RF dead zones (signal < 0.3)
4. Baseline robot uses standard A* ignoring RF
5. Server streams position updates at 15 Hz
6. Race ends when both robots reach goal

Physics robot avoids dead zones → fewer signal drops → more reliable operation.
