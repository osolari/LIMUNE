LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
TECTONIC := tectonic
BUILD := build

.PHONY: all paper clean
all: paper

paper:
	mkdir -p $(BUILD)
	@if command -v latexmk >/dev/null 2>&1; then \
		cd limune-paper && $(LATEXMK) -outdir=../$(BUILD) -jobname=limune-paper main.tex; \
	elif command -v $(TECTONIC) >/dev/null 2>&1; then \
		cd limune-paper && $(TECTONIC) --outdir ../$(BUILD) main.tex && mv -f ../$(BUILD)/main.pdf ../$(BUILD)/limune-paper.pdf; \
	else \
		echo "Error: neither latexmk nor tectonic found on PATH" >&2; exit 1; \
	fi

clean:
	rm -rf $(BUILD) limune-paper/build
