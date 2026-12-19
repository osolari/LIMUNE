LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
TECTONIC := tectonic
BUILD := build

.PHONY: all paper clean

all: paper

$(BUILD):
	mkdir -p $(BUILD)

# Single-column report (the only layout used by this paper).
paper: | $(BUILD)
	@if command -v latexmk >/dev/null 2>&1; then \
		$(LATEXMK) -outdir=$(BUILD) -jobname=saim-paper main.tex; \
	elif command -v $(TECTONIC) >/dev/null 2>&1; then \
		$(TECTONIC) --outdir $(BUILD) main.tex && mv -f $(BUILD)/main.pdf $(BUILD)/saim-paper.pdf; \
	else \
		echo "Error: neither latexmk nor tectonic found on PATH" >&2; exit 1; \
	fi

clean:
	rm -rf $(BUILD)
