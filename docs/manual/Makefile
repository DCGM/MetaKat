# Build the MetaKat PDF manual. See README.md.
WIKI ?= wiki

.PHONY: pdf tex deps wiki check-drift clean

pdf: deps
	python3 build.py --wiki-dir $(WIKI)

tex: deps
	python3 build.py --wiki-dir $(WIKI) --tex

deps: node_modules/.bin/mmdc

node_modules/.bin/mmdc: package.json
	PUPPETEER_SKIP_DOWNLOAD=1 npm install --no-audit --no-fund
	touch $@

# Move the wiki submodule to the newest wiki revision.
wiki:
	git submodule update --init --remote wiki

check-drift:
	python3 check_drift.py --wiki-dir $(WIKI)

clean:
	rm -rf build
