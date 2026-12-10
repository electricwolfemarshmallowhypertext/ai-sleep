# AI Sleep Constructs

Can maintenance breaks help AI models remember what they learn? This research project uses GPT-2 to find out.

The demo runs GPT-2 on your computer, measures prediction time and model memory, and shows it pause and resume.

One maintenance step improved GPT-2's scores on ordinary text. In adaptive sleep, GPT-2 answered 6.27% of factual questions correctly with or without that step. [Benchmark results and reproduction steps](docs/gpt2-benchmark.md)

## Try it

Use Python 3.12 and run these commands from the repository folder. On Windows, use `py -3.12` in place of `python`.

```sh
python -m pip install -e ".[huggingface]"
python examples/simple_lm_example.py --mode real
```

The first run downloads the GPT-2 model files. If you already have a local copy, add `--offline --model-path path/to/gpt2`. To try the demo without downloading a model, use `--mode mock`.

## License and citation

Licensed under [CC BY-NC-SA 4.0](LICENSE). Credit Tionne Smith, Antiparty, Inc.

Smith, T. (2025). [AI Sleep Constructs: Implementing Chronological Intelligence in Stateful Systems](https://doi.org/10.5281/zenodo.17547016). Zenodo.
