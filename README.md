# Straw

Straw is a lossless audio codec intended for efficiently storing multichannel audio.

# Installation

#### From GitHub

```shell
git clone https://github.com/KLZ-0/straw2.git && cd straw2
```

Setting up the environment:
```shell
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python setup.py build_ext --inplace
```

# Usage

## Wrapper

NOTE: The input to the wrapper needs to have a sample rate of 24 kHz.

### Encoder

The default lossy codec is MP3:

```shell
python src/wrapper/encoder.py -i eval-data/clean_tone_24khz.wav
```

For Encodec:

```shell
python src/wrapper/encoder.py -i eval-data/clean_tone_24khz.wav --lossy-codec ecdc --lossy-extension .ecdc
```

### Decoder

MP3:

```shell
python src/wrapper/decoder.py -i eval-data/clean_tone_24khz.mp3
```

Encodec:

```shell
python src/wrapper/decoder.py -i eval-data/clean_tone_24khz.ecdc
```

## Neural Predictor

This will simulate linear prediction, neural predictor and residual neural predictor and evaluate the results.

```shell
export PYTHONPATH=src
python -m straw -i eval-data/clean_tone.wav
```
## Generate figures

Specific figures need to be enabled manually in `src.figures.__init__.py`. Some figures were generated using a one minute exerpt from the AMI Corpus EN2001a, so not all figures will match the ones in the thesis.

```shell
export PYTHONPATH=src
python -m straw -i eval-data/clean_tone.wav --figures --figures-show --figures-prefix="speech_"
```
