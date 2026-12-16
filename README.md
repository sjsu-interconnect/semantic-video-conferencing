# Semantic-Aware Video Compression Architecture for Video Conferencing

CS298 Master's Project, San José State University (December 2026)
**Author:** Dhareshwar Sowmya Rao · **Advisor:** Dr. Genya Ishigaki
**Committee:** Dr. Navrati Saxena, Dr. Vuthea Chheang

A semantic video-call system that splits every frame into a **region of interest (ROI)**, the speaker and any
object the speaker names by voice, and a **region of non-interest (RONI)**, the rest of the scene.

- The **ROI** is encoded with the pre-trained Stable Diffusion VAE (`sd-vae-ft-mse`). After each key frame, only
  the changes of the 8-bit latent are sent (delta coding at step 8), compressed with an adaptive arithmetic coder.
- The **RONI** is never sent as pixels. Florence-2 describes it as a short JSON text (about 1.5 kbit), and
  GLIGEN redraws it at the receiver.
- **Dynamic segmentation:** say *"Hey Computer, show this phone"* and the object is added to the ROI
  (Whisper → Florence-2 → optical-flow tracking).

At the same person CLIP similarity, the system needs **9–51% fewer bits than H.265** and **61–90% fewer than
CompressAI SSF** in Scenarios 1–3.

![Architecture](docs/architecture_edge_dynamic_roi.png)

## Results (bitrate in kbps for the same person CLIP)

| Scenario | Ours | H.265 | H.264 | CompressAI SSF | ROI H.265 + text | ROI H.264 + text |
|---|---|---|---|---|---|---|
| 1. VCD, still background (CLIP 0.976) | **223** | 246 | 263 | 917 | 258 | 237 |
| 2. Own walking clips (CLIP 0.971) | **325** | 521 | 644 | 1659 | 388 | 349 |
| 3. VCD people, moving background (CLIP 0.969) | **258** | 527 | 575 | 2689 | 281 | 268 |
| 4. Own clips, shaking handheld camera (CLIP 0.962) | 299 | 252 | 287 | 762 | 233 | **210** |
| 5. Own moving person and camera (CLIP 0.962) | 222 | 290 | 294 | 1126 | 196 | **158** |

With a shaking camera (Scenarios 4 and 5), H.264/H.265 code the person more cheaply, because our codec has no
motion compensation yet (see Future Work in the report).

## Repository layout

```
.
├── client/                         runs on the users' laptops (no GPU, no AI models)
│   ├── client_sender.py            webcam + mic → Edge Server 1 (JPEG q90 + 16 kHz audio, port 7000)
│   ├── client_receiver.py          Edge Server 2 → window + speakers (port 7200), Windows/macOS/Linux
│   └── requirements.txt
├── edge/                           runs on the GPU edge servers
│   ├── edge1_encoder.py            SegFormer-B0, SD-VAE encoder, Florence-2, Whisper voice commands
│   ├── edge2_decoder.py            SD-VAE decoder, GLIGEN, composite ROI over RONI
│   └── requirements.txt
├── eval/                           offline evaluation (all numbers in the report)
│   ├── v3_codec.py                 our codec: 8-bit quantization, delta coding, arithmetic coder
│   ├── make_segmented.py           person-on-black clips
│   ├── eval_segmented.py           ours + ROI H.264/H.265 on the segmented clips
│   ├── eval_h264_h265.py           entire-frame H.264/H.265 (FFmpeg, preset medium)
│   ├── eval_ssf.py                 entire-frame CompressAI SSF (levels 1, 2, 3, 5, 7)
│   ├── overhead_bits.py            ROI outline + headers + RONI text
│   ├── scenario_results.py         bitrate at the same CLIP (log-bitrate interpolation)
│   ├── make_final_graphs.py        report graphs
│   └── eval_common.py, codec_common.py, semantic_common.py, v2_codec.py, main_person.py   (helpers)
├── infra/                          Terraform for the AWS edge servers
│   ├── main.tf, variables.tf, outputs.tf, user_data.sh
│   └── terraform.tfvars.example
├── docs/                           figures, report PDF, slides
└── README.md
```

## Requirements

| | Edge servers | Clients |
|---|---|---|
| Hardware | 1 NVIDIA GPU, at least 16 GB (T4 for the evaluation, A10G for the live call) | any laptop with webcam and mic |
| OS / image | AWS Deep Learning AMI (Ubuntu 22.04, PyTorch 2.7, CUDA) | Windows, macOS or Linux, Python 3.10+ |
| Packages | `torch`, `diffusers`, `transformers`, `accelerate`, `opencv-python`, `numpy` (see `edge/requirements.txt`) | `opencv-python`, `numpy`, `sounddevice` |
| Evaluation only | `ffmpeg` (libx264, libx265), `compressai`, `open_clip_torch`, `lpips`, `scikit-image` | — |

Models are downloaded from Hugging Face on the first run: `s3nh/SegFormer-b0-person-segmentation`,
`stabilityai/sd-vae-ft-mse`, `florence-community/Florence-2-base`, GLIGEN (`masterful/gligen-1-4-generation-text-box`),
Whisper `base.en`.

## Running the live call

**1. Create the edge server(s)** (AWS account and SSH key needed):

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars   # set your IP, key name, region
terraform init
terraform apply
```

**2. Start the decoder, then the encoder,** each in its own SSH window:

```bash
# window 1: Edge Server 2 (decoder)
python edge/edge2_decoder.py --vae sd --edge-erode 25 --harmonize 0

# window 2: Edge Server 1 (encoder); use 127.0.0.1 if both run on one server
python edge/edge1_encoder.py --vae sd --dilate 30 --object-grow 30 --edge2 <EDGE2_IP> --asr-window 4
```

**3. Start the clients** on the two laptops:

```bash
pip install -r client/requirements.txt
python client/client_receiver.py <EDGE2_IP>     # receiver; add --no-audio if there is no speaker
python client/client_sender.py   <EDGE1_IP>     # sender
```

Voice commands: *"Hey Computer, show this laptop"*, *"Hey Computer, stop showing the laptop"*.
You can also type `show laptop`, `stop laptop` or `new background` in the encoder window.

**4. Shut the servers down afterwards** so they stop costing money:

```bash
cd infra && terraform destroy
```

Ports: 7000 (sender → Edge 1), 7100 (Edge 1 → Edge 2), 7200 (Edge 2 → receiver), all TCP.
Every message has a 5-byte header (1-byte type, 4-byte length), followed by the data.

## Running the evaluation

The evaluation runs the encoder and decoder on one GPU server (`g4dn.xlarge`, T4) on clips read from disk.
All clips are 640 × 360; 150 frames at 15 fps are used.

```bash
cd eval
python make_segmented.py   --clips <CLIPS_DIR>        --out <SEG_DIR>
python eval_segmented.py   --clips <SEG_DIR>          --out results/s1_seg
python eval_h264_h265.py   --clips <CLIPS_DIR>        --out results/s1_full
python eval_ssf.py         --clips <CLIPS_DIR>        --out results/s1_ssf
python overhead_bits.py    --clips <CLIPS_DIR>        --out results/s1_overhead
python scenario_results.py --seg results/s1_seg/s1_seg_per_clip.csv \
                           --full results/s1_full/s1_full_per_clip.csv \
                           --overhead results/s1_overhead/overhead_per_clip.csv \
                           --title "Scenario 1" --tag s1
```

Metrics: person CLIP (ViT-B/32), LPIPS (AlexNet), PSNR and SSIM, all inside the same person mask.
Compression ratio = 82,944 kbps ÷ compressed bitrate.

### Datasets

- **VCD** (Video Conferencing Dataset, Naderi et al., ICASSP 2024): public. Download it from its authors; it is
  not included here.
- **Own recordings** (Scenarios 2, 4, 5): not included, because they show real people.

## Live system vs evaluation

The live demo sends the 8-bit latent and an uncompressed mask (about 5.2 Mbps). The delta coding and the
arithmetic coder (about 230 kbps) are used only in the offline evaluation, which produces all reported numbers.
Adding them to the live system needs only the decoder to reverse those steps.

## Citation

```bibtex
@mastersthesis{rao2026semantic,
  author = {Dhareshwar Sowmya Rao},
  title  = {Semantic-Aware Video Compression Architecture for Video Conferencing},
  school = {San Jos\'e State University},
  year   = {2026},
  type   = {Master's Project (CS298)}
}
```
