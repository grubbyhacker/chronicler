DOCKER ?= docker
COMPOSE ?= $(DOCKER) compose
SERVICE ?= chronicler
RUN_ARGS ?=

.PHONY: docker-config docker-build docker-run docker-run-no-model docker-help docker-shell docker-verify docker-clean

docker-config:
	$(COMPOSE) config

docker-build:
	$(COMPOSE) build $(SERVICE)

docker-run: docker-build
	$(COMPOSE) run --rm $(SERVICE) python main.py $(RUN_ARGS)

docker-run-no-model: docker-build
	$(COMPOSE) run --rm $(SERVICE) python main.py --skip-model $(RUN_ARGS)

docker-help: docker-build
	$(COMPOSE) run --rm -e YOUTUBE_SOURCE_URL= $(SERVICE) python main.py --help

docker-shell: docker-build
	$(COMPOSE) run --rm --entrypoint sh $(SERVICE)

docker-verify: docker-build
	$(COMPOSE) run --rm -e YOUTUBE_SOURCE_URL= $(SERVICE) sh -lc 'id && touch /tmp/probe && touch /app/output/probe && if touch /app/blocked 2>/tmp/rootfs.err; then echo unexpected-write-success; exit 1; else cat /tmp/rootfs.err; fi && rm -f /tmp/probe /app/output/probe'

docker-clean:
	$(COMPOSE) down --remove-orphans
