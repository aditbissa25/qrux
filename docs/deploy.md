# Running and deploying Qrux

## Run locally

```bash
git clone https://github.com/aditbissa25/qrux.git
cd qrux
python3 -m pip install -r requirements.txt     # Flask; the NLP engine itself is pure Python

python3 cli.py --demo                          # terminal: every pipeline stage, step by step
python3 cli.py "Differentiate between TCP and UDP."
python3 cli.py --eval                          # re-run the held-out evaluation

cd web && npm install && npm run build && cd ..
python3 server.py                              # http://127.0.0.1:5000  (web app + /api)
```

`server.py` prints a trace of each request in the terminal (tokens, POS tags, parse root, grammar frame,
prediction, per-stage timing), so the backend can be watched live during a demo.

For frontend development with hot reload, run `python3 server.py` in one terminal and
`cd web && npm run dev` in another; Vite proxies `/api` to Flask.

## Deploy on Vercel

The repository is ready for Vercel as it is:

- `web/` is built into static files (`web/dist`),
- `api/index.py` exposes the Flask app as one Python serverless function,
- `vercel.json` routes every `/api/...` request to that function.

Steps:

1. Sign in at https://vercel.com with GitHub.
2. **Add New → Project**, import `aditbissa25/qrux`.
3. Keep the defaults (Vercel reads `vercel.json`); click **Deploy**.

Or from a terminal: `npm i -g vercel && vercel --prod` in the repository folder.

The function loads the models in under a second on a cold start and answers a question in a few
milliseconds. The API is stateless: an edited grammar or taught corrections travel with each request.

## Re-train everything from scratch

```bash
python3 -m pip install -r requirements-dev.txt
bash scripts/train_all.sh       # downloads UD English EWT + GUM, trains lemmatizer, tagger, parser,
                                # classifier, then evaluates and runs the tests
```
