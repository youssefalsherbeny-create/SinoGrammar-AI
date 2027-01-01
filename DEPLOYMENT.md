# Deploying SinoGrammar AI with Streamlit Community Cloud

## Current deployment status

The original v1 app is live at https://sinogrammar-ai.streamlit.app/ and remains connected to the `main` branch. The v2 neural preview is isolated on `development`; it is not deployed and must not replace v1 until its results and resource use have been reviewed.

## Deploy directly from GitHub

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with the GitHub account that owns `youssefalsherbeny-create/SinoGrammar-AI`.
2. If prompted, connect or authorize the Streamlit GitHub app for access to this public repository.
3. In the workspace, click **Create app**. Choose **Yup, I have an app**.
4. To preserve the current production app, do not change its existing settings. For a separate v2 preview app, create a new Streamlit app and select repository `youssefalsherbeny-create/SinoGrammar-AI`, branch `development`, and main file path `app_v2.py`. The v2 model artifact must also be available at `artifacts/v2/` in the deployed branch; the Actions ZIP is currently a temporary download, not a permanent hosting location.
5. Open **Advanced settings** and select **Python 3.11**. The model was trained with Python 3.11.18 and scikit-learn 1.9.1; the exact package versions are pinned in `requirements.txt`.
6. Click **Deploy** and wait for dependency installation and startup to finish.
7. Open the generated `streamlit.app` URL and complete the checks below.

No Visual Studio Code session, ZIP upload, dataset download, or model training is required for cloud deployment. Community Cloud installs the runtime packages from the root `requirements.txt` and runs `app.py` from the repository.

## How the pretrained model is loaded

- The main-branch GitHub Actions workflow tests the code and trains the model using the five official CMLGED folds.
- CI verifies that regenerated `artifacts/metrics.json` matches the committed metrics snapshot.
- After a successful main-branch run, CI publishes the trained model and its SHA-256 checksum to the public GitHub Release `sinogrammar-model-v1`.
- On first startup, the app downloads both release assets, verifies the SHA-256 checksum, and then loads the model.
- The dataset is not redistributed in this repository and is not needed for inference.

## Runtime and development dependencies

- `requirements.txt` contains only the pinned packages needed to run the Streamlit app.
- `requirements-dev.txt` includes the runtime requirements plus pytest and Ruff for local development and CI.
- The CI workflow installs `requirements-dev.txt`; Streamlit Community Cloud uses `requirements.txt`.

## Final verification checklist

- [ ] Main-branch GitHub Actions run completed successfully after the latest v1 commit.
- [ ] For a v2 preview, development-branch tests and model training completed successfully, and the model artifact is hosted in the deployment branch.
- [ ] Release `sinogrammar-model-v1` contains both `sinogrammar_model.joblib` and `sinogrammar_model.joblib.sha256`.
- [ ] Streamlit Community Cloud build completed successfully.
- [ ] The app opens from its public `streamlit.app` URL.
- [ ] A Traditional Chinese input is accepted and returns supported labels or the explicit no-prediction message.
- [ ] The Evaluation tab displays the recorded metrics and per-category F1 table.
- [ ] The app clearly explains its research scope and limitations.
- [ ] README's Live demo line is updated only after the public URL has been tested.

## Notes

- Community Cloud deployment is separate from GitHub Actions. A successful CI run does not, by itself, mean that a public app has been deployed.
- The app updates from the connected GitHub repository when changes are pushed to the selected branch. Keep the v1 app on `main`; use a separate Streamlit app for `development`.
- Community Cloud resource limits and availability apply; check its current documentation before relying on it for a high-stakes live presentation.
- The existing `render.yaml` is retained as an optional Render configuration. It is not used during Streamlit Community Cloud deployment.
- Never commit account passwords, API keys, or other secrets to this repository.
