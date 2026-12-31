# Deploying SinoGrammar AI

## Current deployment status

The repository contains a Render Blueprint, but the service is **not deployed yet**. No public demo URL exists until you create the service, wait for the build, and test the running app.

## Deploy with Render

1. Sign in to Render and choose **New → Blueprint**.
2. Connect the GitHub account that owns `youssefalsherbeny-create/SinoGrammar-AI`.
3. Select this repository and the `improve/chinese-text-normalization` branch.
4. Review the Blueprint named `sinogrammar-ai` and approve its creation.
5. Wait for the build to finish. The build installs the pinned requirements, downloads the official CMLGED folds, and trains the model before starting Streamlit.
6. Open the generated `onrender.com` URL and test a few Traditional Chinese sample sentences.
7. Only after the app loads and the health check succeeds, add the real URL to the README's **Live demo** line and set the repository's GitHub Homepage to that same URL.

Render's Blueprint setup and YAML fields are documented at:
https://render.com/docs/infrastructure-as-code
https://render.com/docs/blueprint-spec

## Important deployment notes

- The Blueprint currently targets the existing PR branch so the unmerged work can be previewed without merging PR #1.
- After PR #1 is merged, change the `branch` field in `render.yaml` to `main` and redeploy from the main branch.
- The build generates `artifacts/sinogrammar_model.joblib`; the model is intentionally not committed to Git.
- The build downloads CMLGED and performs five-fold evaluation for both the character model and the word baseline. This can take several minutes and may exceed the resources or build limits of a free hosting plan. If the build fails for memory or time reasons, use a plan with more resources rather than weakening the evaluation or changing the reported metrics.
- A free service may sleep when inactive and can take time to wake up. Check Render's current plan limits before relying on it for a live presentation.
- Do not put account passwords, API keys, or other secrets in this repository.

## Final verification checklist

- [ ] Render build completed successfully.
- [ ] Health check reports the service as healthy.
- [ ] App loads from the public URL.
- [ ] A Chinese input is accepted and returns one or more supported labels, or the explicit no-prediction message.
- [ ] Evaluation tab shows the recorded metrics.
- [ ] README Live demo line updated with the verified URL.
- [ ] GitHub repository Homepage set to the verified URL.
