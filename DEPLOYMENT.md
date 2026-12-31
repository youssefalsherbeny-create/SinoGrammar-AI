# Deploying SinoGrammar AI

## Current deployment status

The Render Blueprint is prepared, but the service is **not deployed yet**. No public demo URL exists until a Render service is created, deployed, and tested.

## Deploy with Render

1. Sign in to Render and choose **New → Blueprint**.
2. Connect the GitHub account that owns `youssefalsherbeny-create/SinoGrammar-AI`.
3. Select this repository and the `main` branch.
4. Review the Blueprint named `sinogrammar-ai` and approve its creation.
5. Wait for the build to install the pinned requirements. The build does not download CMLGED or run training.
6. The app downloads the prebuilt model and its SHA-256 checksum from the public GitHub Release `sinogrammar-model-v1` on first startup when no local model file is present.
7. Open the generated `onrender.com` URL and test several Traditional Chinese sample sentences, including a case where no labels are predicted.
8. Only after the app loads and the health check succeeds, add the real URL to the README's **Live demo** line and set the repository's GitHub Homepage to that same URL.

## Model release and reproducibility

- The main-branch GitHub Actions workflow trains the model using the official five CMLGED folds.
- CI compares the regenerated `artifacts/metrics.json` with the committed snapshot and fails if the metrics drift.
- After a successful main-branch run, CI publishes the trained model and its SHA-256 checksum as assets in the stable GitHub Release `sinogrammar-model-v1`.
- The app verifies the checksum before loading a downloaded model.
- The Render build command only installs the pinned dependencies; inference uses the prebuilt release model and does not perform cross-validation training.
- The local VS Code ZIP produced by CI includes the model and metrics, so it can run without downloading the model.

Render's Blueprint setup and YAML fields are documented at:
https://render.com/docs/infrastructure-as-code
https://render.com/docs/blueprint-spec

## Important deployment notes

- Python is pinned to 3.11.18 and scikit-learn to 1.9.1 to match the model artifact's training environment.
- Automatic deploys are disabled in the Blueprint to avoid a race between the Render build and CI publishing the new model release. After the main-branch CI run succeeds and the release assets are available, trigger a deploy in Render.
- A free service may sleep when inactive and can take time to wake up. Check Render's current plan limits before relying on it for a live presentation.
- Do not put account passwords, API keys, or other secrets in this repository.

## Final verification checklist

- [ ] Main-branch CI completed successfully.
- [ ] GitHub Release `sinogrammar-model-v1` contains the model and checksum assets.
- [ ] Render build completed successfully.
- [ ] Health check reports the service as healthy.
- [ ] App loads from the public URL.
- [ ] A Chinese input is accepted and returns supported labels or the explicit no-prediction message.
- [ ] Evaluation tab shows the recorded metrics and per-category F1 table.
- [ ] README Live demo line updated with the verified URL.
- [ ] GitHub repository Homepage set to the verified URL.
