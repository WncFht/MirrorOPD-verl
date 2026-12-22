TECTONIC ?= /tmp/opd-angle/tectonic

.PHONY: all en zh clean

all: en zh

en:
	$(TECTONIC) -X compile main_en.tex

zh:
	$(TECTONIC) -X compile main_zh.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc main_en.pdf main_zh.pdf
