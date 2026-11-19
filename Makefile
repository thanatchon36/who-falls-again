PY=PYTHONPATH=src python3
.PHONY: all data theory empirics microsim sensitivity design figures numbers paper test quick clean web
all: data theory empirics microsim sensitivity design figures numbers paper
data:        ; $(PY) -m scamwarn.data
theory:      ; $(PY) -m scamwarn.sdt
empirics:    ; $(PY) -m scamwarn.empirics
microsim:    ; $(PY) -m scamwarn.microsim
sensitivity: ; $(PY) -m scamwarn.sensitivity
design:      ; $(PY) -m scamwarn.experiment && $(PY) -m scamwarn.hte && $(PY) -m scamwarn.hte mc 20 && $(PY) -c "from scamwarn import experiment as e; e.probit_mc(40)"
figures:     ; $(PY) -m scamwarn.stimuli && $(PY) -m scamwarn.figures && cd paper/stimuli && xelatex -interaction=nonstopmode stimuli_fig.tex && cp stimuli_fig.pdf ../figures/fig16_stimuli.pdf
numbers:     ; $(PY) -m scamwarn.numbers
paper:       ; cd paper && latexmk -pdf -interaction=nonstopmode paper.tex
test:        ; PYTHONPATH=src python3 -m pytest -q tests
clean:       ; cd paper && latexmk -C
web:         ; python3 scripts/web_paper.py
