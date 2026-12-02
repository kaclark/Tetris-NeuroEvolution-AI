FROM python:3.12-slim AS build
WORKDIR /app
RUN pip install --no-cache-dir neat-python==1.1.0
COPY model_io.py tetris_game.py placement.py web.py ./
COPY data/champion.pickle ./data/champion.pickle
COPY web/ ./web/
RUN python web.py

FROM python:3.12-slim
COPY --from=build /app/dist/ /site/
WORKDIR /site
USER 65532:65532
EXPOSE 8282
CMD ["python", "-m", "http.server", "8282", "--bind", "0.0.0.0", "--directory", "/site"]
