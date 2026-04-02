DOCKER ?= docker
COMPOSE ?= $(DOCKER) compose
SERVICE ?= chronicler

.PHONY: docker-config docker-build docker-run docker-help docker-shell docker-verify docker-clean

docker-config:
	$(COMPOSE) config

docker-build:
	$(COMPOSE) build $(SERVICE)

docker-run: docker-build
	$(COMPOSE) run --rm $(SERVICE)

docker-help: docker-build
	$(COMPOSE) run --rm -e YOUTUBE_SOURCE_URL= $(SERVICE) python main.py --help

docker-shell: docker-build
	$(COMPOSE) run --rm --entrypoint sh $(SERVICE)

docker-verify: docker-build
	$(COMPOSE) run --rm -e YOUTUBE_SOURCE_URL= $(SERVICE) sh -lc 'id && touch /tmp/probe && touch /app/output/probe && if touch /app/blocked 2>/tmp/rootfs.err; then echo unexpected-write-success; exit 1; else cat /tmp/rootfs.err; fi && rm -f /tmp/probe /app/output/probe'

docker-clean:
	$(COMPOSE) down --remove-orphans
