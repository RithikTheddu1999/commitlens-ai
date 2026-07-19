# CommitLens AI Frontend

This is the Next.js dashboard for CommitLens AI. It provides the active research
workbench at `/`, including the commitment ledger, evidence room, agent execution
view, governance queue, export controls, and printable report.

## Local Development

Install dependencies from the frontend directory:

```sh
bun install --frozen-lockfile
```

Run only the frontend:

```sh
bun run dev
```

Or start the full local demo from the repository root:

```sh
./scripts/run_demo.sh
```

By default the frontend expects the API at `http://127.0.0.1:8000`. Override it
with `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local` when needed.

## Checks

From the repository root:

```sh
./scripts/lint.sh
./scripts/test.sh
```
