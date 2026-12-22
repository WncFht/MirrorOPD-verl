TECTONIC ?= $(if $(wildcard /tmp/opd-angle/tectonic),/tmp/opd-angle/tectonic,tectonic)
TECTONIC_FLAGS ?= --reruns 4
MAIN := theory_main
SOURCES := $(wildcard *.tex)

.PHONY: all check clean
.DELETE_ON_ERROR:
all: $(MAIN).pdf

$(MAIN).pdf: $(SOURCES) references.bib $(wildcard figures/*.png figures/*.pdf) ../latex/icml2026.bst ../latex/fonts/NotoSerifCJKsc-Regular.otf Makefile
	@set -eu; \
	if test -z "$${FONTCONFIG_FILE:-}" && ! test -f /etc/fonts/fonts.conf; then \
		config=$$(mktemp); trap 'rm -f "$$config"' EXIT; \
		printf '%s\n' '<fontconfig/>' > "$$config"; export FONTCONFIG_FILE="$$config"; \
	fi; \
	"$(TECTONIC)" $(TECTONIC_FLAGS) --keep-logs $(MAIN).tex

check:
	@$(MAKE) --no-print-directory -B $(MAIN).pdf
	@test -s $(MAIN).log && test -s $(MAIN).blg
	@if grep -En '^!|^Warning--|^Error|[Ww]arning:|Missing character:|(Overfull|Underfull) \\[hv]box|undefined (references|citations)' $(MAIN).log $(MAIN).blg; then exit 1; fi
	@if grep -En -- '\\\[|\\\]|\\(d?frac|tfrac|mathcal|mathbb|mathbf|mathrm|widehat|widetilde|overline|bar|dot|sqrt)[^{]|---|—' $(SOURCES); then exit 1; fi
	@echo "TeX source and final log checks passed."

clean:
	rm -f $(addprefix $(MAIN).,aux log out toc pdf xdv bbl blg)
