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

Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and fill in your own Copernicus Data Space OAuth client credentials and private research access password. **Never commit the actual secrets file.** It is excluded in `.gitignore`.

For a Streamlit Community Cloud deployment, configure the same TOML values in the app's private Secrets settings, not in GitHub. The research archive works without secrets. The live explorer is locked unless a research password is configured. A configured password protects the free API quota; this is not a full account-management or authentication system. Avoid enabling public unrestricted satellite requests.

Choose a location (case-insensitive, state/country optional), draw a small rectangle or enter coordinates, select two non-overlapping periods of at most 90 days, then unlock and run the analysis. Results include true-colour imagery, NDVI, greenness change, candidate-cluster centroids and JSON/CSV/GeoJSON downloads. Request limits and satellite data availability depend on the provider's free tier; no paid services are required by the application.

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

[Homepage preview (desktop browser screenshot)](docs/homepage-preview.png)
