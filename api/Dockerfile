FROM oven/bun:1
WORKDIR /app
COPY api/package.json ./
RUN bun install
COPY api/src ./src
COPY api/public ./public
COPY api/tsconfig.json ./
COPY db/migrations ./migrations
COPY samples ./samples
COPY evals /evals
COPY VERSION ./VERSION
ENV MIGRATIONS_DIR=/app/migrations PUBLIC_DIR=/app/public SAMPLES_DIR=/app/samples GOLD_DIR=/evals/gold VERSION_FILE=/app/VERSION
EXPOSE 3000
CMD ["sh", "-c", "bun src/db/migrate.ts && bun src/index.ts"]
