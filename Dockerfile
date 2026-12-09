FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY openpitch ./openpitch
RUN pip install --no-cache-dir .
ENV OPENPITCH_DATA=/data OPENPITCH_HOST=0.0.0.0 OPENPITCH_PORT=8787
VOLUME /data
EXPOSE 8787
CMD ["openpitch", "serve"]
