# Canopy · ForestWatch-AI

Canopy is a satellite-based vegetation monitoring research prototype. It combines an interactive global NDVI explorer with the original Rondônia, Brazil research archive.

## Start the dashboard

Use Python 3.12 or 3.13. The dashboard does **not** require PyTorch, raw training imagery or the trained checkpoint; it displays the archived results in SQLite and the published research files. The live explorer uses the Copernicus API.

```bash
python -m venv venv
# Activate the environment using the command for your operating system below.
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Activate your virtual environment before installing dependencies (in Windows PowerShell: `.\venv\Scripts\Activate.ps1`; on Linux/macOS: `source venv/bin/activate`).

### Live Global Explorer

Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and fill in your own Copernicus Data Space OAuth client credentials. **Never commit the actual secrets file.** For Streamlit Community Cloud, enter the same TOML values in the app's private Secrets settings. No visitor password is required; the old `[global_explorer]` password is ignored.

Public comparisons are limited to 10 new attempts per UTC day across the running deployment and 3 per browser session, with one new analysis at a time and a 20-second cooldown. Each comparison uses two Process API requests plus authentication; failed attempts count toward the allowance. Identical comparisons are cached for up to 24 hours (up to 12 results, subject to eviction and restart). The shared SQLite budget persists on the same writable filesystem; a deployment replacement can reset it, and the provider's own quotas remain authoritative. This is a best-effort usage guard, not a billing guarantee or identity-based rate limit. If the credential or usage store is unavailable, the explorer pauses new analysis and the published archive remains accessible.

Choose a location (state/country optional), draw a small rectangle or enter coordinates, choose two non-overlapping observation periods, and run the comparison. Results include true-colour imagery, NDVI, changes, candidate-cluster centroids and JSON/CSV/GeoJSON downloads. No paid services are required by the application itself.

## Science and scope

- **Global Explorer**: on-demand comparisons of Sentinel-2 L2A imagery, using clear land pixels and NDVI thresholds. Area is calculated geodesically in WGS84. The raster is 512 × 512; effective pixel size depends on area. The global tool does not run the U-Net.
- **Rondônia archive**: the original 2019–2026 comparison, weak-label U-Net training and evaluation, spatial hotspot extraction and SQLite backend. The archive contains 981 hybrid candidates, including 98 candidates detected by both methods. Candidate detections are **not independently confirmed deforestation**.
- Model evaluation uses NDVI-derived weak labels, not field-verified labels. High held-out F1 does not prove worldwide model generalization or reliable deforestation classification.
- The two observation periods may contain several acquisition dates. Seasonal effects, crop cycles, clouds, fires and preprocessing can change NDVI.
- The homepage photograph is decorative and is not part of the scientific study, training set or analysis imagery.

## Tests

```bash
python scripts/backend.py
python -m unittest discover -s tests -v
```

The offline tests use the real archived database and synthetic/mocked satellite inputs. They do not consume API credits or require credentials. A live satellite request and map tile availability must be checked after deployment with administrator-provided secrets.

For the original training workflow, see `PROJECT_CONTEXT.md` and `requirements-research.txt`.

## Photography

Homepage photograph: [Aerial View of Amazon River Bend with Lush Rainforest](https://www.pexels.com/photo/aerial-view-of-amazon-river-bend-with-lush-rainforest-29759408/) by Gustavo Denuncio, downloaded from Pexels under the [Pexels license](https://www.pexels.com/license/). The photo is included as a website design asset with attribution.

## Map assets and preview

The dashboard bundles Leaflet 1.9.4, Leaflet.draw 1.0.2 and jQuery Slim 3.7.1 so that map controls and candidate geometry do not depend on public JavaScript CDNs. Their respective licenses are in `dashboard/assets/map/`. Base-map tiles still require internet access and provider availability. Manual geographic coordinate selection is available as a fallback.

The original design preview is retained in the repository history.
