# ForestWatch AI: Project Context

## Objective
Detect potential deforestation by comparing two Sentinel-2 images of the same
area from different dates. Start with NDVI differencing, then add a PyTorch
U-Net segmentation model. Show forest loss, area statistics and interactive
maps in a Streamlit + Folium dashboard.

## Constraints
- Windows 10/11, VS Code, Python 3.11 or 3.12
- Zero cost: no paid APIs, subscriptions or cloud resources
- Real Sentinel-2 imagery only (no fabricated results)
- Free GPU for training via Google Colab only
- 7-day MVP, one tested module at a time
- Beginner-friendly commented code, minimal dependencies

## Tech Stack
Python, NumPy, Rasterio, Matplotlib, PyTorch, Streamlit, Folium, SQLite,
Google Colab, GitHub

## Architecture (planned)
1. Data layer: Sentinel-2 bands (B04 Red, B08 NIR) for date 1 and date 2
   stored in data/raw
2. Preprocessing (src/forestwatch/loader.py): read, align, clip, scale
3. NDVI (src/forestwatch/ndvi.py): (NIR - Red) / (NIR + Red)
4. Change detection (src/forestwatch/change.py): NDVI difference, threshold,
   forest-loss mask
5. Statistics (src/forestwatch/stats.py): loss area in hectares
   (10 m x 10 m pixel = 0.01 ha)
6. ML (notebooks/ on Colab): U-Net trained on patches, weights in models/
7. Storage (database/): SQLite table of analysis runs and results
8. UI (app/): Streamlit dashboard with Folium map overlays

## 7-Day Plan
| Day | Goal |
|-----|------|
| 1 | Project setup, environment, library verification |
| 2 | Download real Sentinel-2 data, load bands with Rasterio |
| 3 | NDVI computation and visualisation |
| 4 | NDVI change detection + area statistics |
| 5 | U-Net on Colab (data patches, training, weights) |
| 6 | Streamlit + Folium dashboard + SQLite |
| 7 | Testing, README, GitHub push, demo |

## Progress
- [ ] Day 1: setup and verification
- [ ] Day 2: data acquisition
- [ ] Day 3: NDVI
- [ ] Day 4: change detection
- [ ] Day 5: U-Net
- [ ] Day 6: dashboard
- [ ] Day 7: polish and release

## Notes / Decisions
- (add decisions and test results here as you go)