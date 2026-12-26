# Build it from the top of the repository:
#   docker build -f apps/orchestrator/deploy/Dockerfile -t anygpt-orchestrator .
FROM oven/bun:1.3.14-debian AS packages
WORKDIR /repo
COPY package.json bun.lock ./
# Bun wants to see every part of the workspace, though it installs only this one.
COPY apps/anyscan/package.json apps/anyscan/
COPY apps/api/package.json apps/api/
COPY apps/homepage/package.json apps/homepage/
COPY apps/langgraph-control-plane/package.json apps/langgraph-control-plane/
COPY apps/ui/package.json apps/ui/
COPY apps/orchestrator/package.json apps/orchestrator/
COPY packages packages
RUN bun install --frozen-lockfile --ignore-scripts --filter anygpt-orchestrator

FROM node:24-trixie-slim AS page
WORKDIR /repo
COPY --from=packages /repo ./
COPY apps/orchestrator apps/orchestrator
RUN cd apps/orchestrator && node scripts/build.mjs

FROM packages AS lean
RUN rm -rf node_modules apps/orchestrator/node_modules && bun install --frozen-lockfile --ignore-scripts --production --filter anygpt-orchestrator && mkdir -p apps/orchestrator/node_modules

FROM node:24-trixie-slim
ENV NODE_ENV=production ORCH_HOST=0.0.0.0 ORCH_BACKUP_DIR=/data/backups ANYGPT_PRICING_FILE=/app/pricing.json
WORKDIR /app/apps/orchestrator
COPY --from=lean /repo/node_modules /app/node_modules
COPY --from=lean /repo/apps/orchestrator/node_modules ./node_modules
COPY --from=page /repo/apps/orchestrator/dist ./dist
COPY apps/orchestrator/package.json ./
COPY apps/orchestrator/src ./src
COPY apps/api/pricing.json /app/pricing.json
RUN mkdir -p /data && chown node:node /data
USER node
VOLUME /data
EXPOSE 3400
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s CMD ["node", "-e", "fetch('http://127.0.0.1:' + (process.env.ORCH_PORT || 3400) + '/healthz').then((r) => process.exit(r.ok ? 0 : 1), () => process.exit(1))"]
ENTRYPOINT ["node", "src/main.ts"]
CMD ["start"]
