# TPU serving fleet mix: who serves LLM inference on which TPU generation, and where (as of 10 Dec 2026)

Scope note: about 17 searches and fetches, run 10 Dec 2026. "Official" means a Google, Alphabet or Anthropic primary page. "Reporting" means press or analysts. Several secondary results came from aggregators. They are labelled as such and should be checked before anyone relies on them.

## 1. What hardware serves Google's Gemini models (Gemini app, AI Studio / Gemini API, Vertex AI)? Any fleet-mix percentages?

### Takeaway
Google says officially that Gemini trains and serves on TPUs. It has never said which generation (v5e, v5p, v6e Trillium, v7 Ironwood) serves which share of Gemini traffic, and I found no fleet-mix percentage from any source. The Gemini 3 Pro model card covers only training hardware ("TPUs", no generation given). Any claim that Ironwood specifically serves Gemini 3 comes from secondary reporting.

### Cited Findings
- **Official (Google Cloud blog, 7 Nov 2025):** "Today's frontier models, including Google's Gemini, Veo, Imagen, and Anthropic's Claude train and serve on Tensor Processing Units (TPUs)." The post also says Ironwood would be "generally available in the coming weeks". Vendor claims for Ironwood: up to 10x the peak performance of v5p, more than 4x the per-chip training and inference performance of v6e, and 9,216-chip superpods. — [Google Cloud blog: Ironwood TPUs and new Axion VMs](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads/)
- **Official (Google blog):** Google describes Ironwood as "the first Google TPU for the age of inference" and as the hardware behind models like Gemini, without giving a Gemini version or traffic share. — [blog.google: Ironwood, the first TPU for the age of inference](https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/); [blog.google: 3 things to know about Ironwood](https://blog.google/products/google-cloud/ironwood-google-tpu-things-to-know/)
- **Official (Gemini 3 Pro model card):** the hardware section says Gemini 3 Pro "was trained using Google's Tensor Processing Units (TPUs)" on TPU Pods, using JAX and ML Pathways. It does not name a generation or describe inference hardware. The Gemini 3.1 Pro card refers back to the Gemini 3 Pro card for hardware. — [Gemini 3 Pro Model Card (PDF)](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf); [Gemini 3.1 Pro model card](https://deepmind.google/models/model-cards/gemini-3-1-pro/)
- **Reporting:** a Substack post says Google told a reporter that Gemini 3 Pro "was fully trained on our custom TPUs", and that inference "currently" runs only on in-house chips. It says Ironwood was "likely" used at least in part, which is the author's inference and not something Google said. — [Café Tech in English: Google challenges Nvidia](https://cafetechinenglish.substack.com/p/google-challenges-nvidia). An aggregator also asserts Gemini 3 was "trained and served on Ironwood", without a primary source. — [letsdatascience.com](https://letsdatascience.com/news/google-launches-gemini-3-and-ironwood-tpus-to-regain-ai-lead-8315e1a0)
- **Official (Q1 2026 earnings, 29 Apr 2026):** Pichai named three compute options: "Our custom TPUs, Axion CPUs and the latest NVIDIA GPUs continue to form the industry's widest variety of compute options."
  - First-party models processed ">16 billion tokens per minute via direct API use … up from 10 billion last quarter".
  - Moving AI Overviews and AI Mode to Gemini 3 "reduced the cost of core AI responses by more than 30%", which Google credits to hardware and engineering improvements.
  - Eighth-generation TPUs are "individually specialized for training and serving": TPU 8t has "three times the processing power of Ironwood", and TPU 8i has "80% better performance per dollar than the prior generation".
  - [blog.google: Q1 2026 CEO remarks](https://blog.google/company-news/inside-google/message-ceo/alphabet-earnings-q1-2026/)
- **Official, via press summary (Q3 2026 earnings, 28 Oct 2026):**
  - First-party model APIs were "processing nearly 32 billion tokens per minute", more than 4x the year-ago level. Q2 was about 22B per minute.
  - Pichai: "strong demand for our TPU systems across a wide range of customers."
  - Cloud revenue was reported at $30.71B, against $15.16B a year earlier ("grew 103%").
  - No TPU generation was tied to Gemini serving.
  - [9to5Google: Alphabet Q3 2026 earnings](https://9to5google.com/2026/10/28/alphabet-q3-2026-earnings/); primary transcript: [Alphabet 2026 Q3 Earnings Transcript (PDF)](https://s206.q4cdn.com/479360582/files/doc_events/2026/Oct/28/2026_Q3_Earnings_Transcript.pdf) (not fetched directly)
- **Official (Cloud Next '26, 22 Apr 2026):** TPU 8t (training) and TPU 8i (inference, RL, low-latency agentic and MoE work) were announced. Google said they "will be available to Cloud customers soon" and gave no date. The infrastructure post says AI Hypercomputer "is the same foundation that powers Google's flagship Gemini models" but does not name a generation. — [Google Cloud blog: AI infrastructure at Next '26](https://cloud.google.com/blog/products/compute/ai-infrastructure-at-next26); [blog.google: eighth-generation TPUs](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/eighth-generation-tpu-agentic-era/)
- **Reporting:** one secondary source says Broadcom designs TPU 8t, MediaTek designs 8i and TSMC fabricates both. It says availability to customers outside Google is targeted for late 2027. — [tech-insider.org](https://tech-insider.org/google-tpu-8t-8i-broadcom-mediatek-nvidia-2026/) (lower reliability). This conflicts with Google's "soon" wording in April 2026.

### Inferences
- Gemini's own serving fleet is almost certainly a mix of v5e, v5p, v6e and v7 Ironwood, with TPU 8i possibly entering internally in late 2026. The Ironwood share is probably rising, since Google markets it as its first inference-focused TPU. No public figure lets anyone weight these generations, so any per-token energy model needs an explicit assumed mix and a sensitivity range.
- Pichai lists NVIDIA GPUs among Google's compute options, but nothing found says Gemini itself is served on GPUs. The "solely in-house chips" claim is reporting, not an official statement.

### Gaps
- No official or reported percentage of Gemini inference by TPU generation.
- No statement on whether the Gemini app, AI Studio and Vertex AI Gemini share one hardware pool.
- I did not confirm whether TPU 8i serves Gemini in production as of Dec 2026.
- I did not read the Q3 2026 transcript PDF directly. The Q3 figures come from a press summary.

## 2. Open-weight models on Vertex AI / Model Garden (Gemma, Llama, Mistral, gpt-oss, DeepSeek, Qwen): GPU or TPU?

### Takeaway
For self-deployed Model Garden endpoints, Google documents a TPU option: one-click "vLLM TPU" on v6e Trillium for a small set of models (Gemma 3 27B, Llama 3.3 70B, Llama 3.1 8B, and Qwen3 32B/8B/4B), next to the default GPU (vLLM) paths. For the managed "Model-as-a-Service" open-model APIs (Llama, gpt-oss, DeepSeek, Qwen, Mistral), I found no Google documentation of the serving hardware.

### Cited Findings
- **Official (Vertex AI docs: vLLM TPU):**
  - One-click vLLM TPU deployment supports google/gemma-3-27b-it, meta-llama/Llama-3.3-70B-Instruct, meta-llama/Llama-3.1-8B-Instruct, Qwen/Qwen3-32B, Qwen3-8B, Qwen3-4B and Qwen3-4B-Instruct-2507.
  - The only TPU type mentioned is v6e: "default quota is 16 Cloud TPU v6e chips", in europe-west4.
  - The page does not mention v5e, v7, gpt-oss or DeepSeek, and says nothing about MaaS hardware.
  - [Vertex AI: Use vLLM TPU](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/open-models/vllm/use-vllm-tpu)
- **Official:** a separate Model Garden page covers vLLM serving on Cloud GPUs for text and multimodal models such as Llama 3.1/3.2. — [Vertex AI: vLLM on Cloud GPUs](https://cloud.google.com/vertex-ai/generative-ai/docs/open-models/vllm/use-vllm); [Vertex AI: prebuilt containers](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/open-models/use-prebuilt-containers)
- **Official (older):** Hex-LLM, Google's TPU serving container, served open models on TPU v5e in Model Garden. — [Google Cloud blog: Hex-LLM on TPUs in Vertex AI Model Garden](https://cloud.google.com/blog/products/ai-machine-learning/hex-llm-on-tpus-in-vertex-ai-model-garden/)
- **Official (Nov 2025):** "enhanced TPU support in vLLM" lets users switch between GPUs and TPUs "with only a few minor configuration changes". GKE Inference Gateway is claimed to cut TTFT by up to 96% and serving cost by up to 30% (vendor "up to" figures). — [Google Cloud blog, 7 Nov 2025](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads/)
- **OpenRouter:** "Google Vertex" is a listed provider with about 41 models. The provider pages do not disclose hardware. — [OpenRouter providers](https://openrouter.ai/providers)

### Inferences
- When an open-weight model is called through Vertex MaaS or through OpenRouter's "Google Vertex" route, the hardware is undisclosed. The default self-deploy path in Model Garden is GPU, and TPU is a documented opt-in only for the listed models on v6e. Treat MaaS open-model serving as "unknown, likely GPU-heavy" unless Google says otherwise. This is my inference: the TPU docs cover only a short list, and the GPU docs are broader.

### Gaps
- No per-model hardware disclosure for Vertex MaaS endpoints (Llama 4, gpt-oss, DeepSeek, Qwen, Mistral).
- Not checked: whether Model Garden cards now offer Ironwood (TPU7x) deployment.
- Not checked: whether Gemma on AI Studio / Gemini API (as opposed to Vertex) runs on TPU. It is plausible but undocumented.

## 3. Third parties serving inference on TPUs (Anthropic, Meta, Apple, others; any OpenRouter TPU provider)

### Takeaway
Anthropic is the only third party with an official, public statement that it serves (not just trains) its production LLM on TPUs. Google and Anthropic both say Claude "train[s] and serve[s]" on TPUs. Neither discloses the share of Claude inference on TPU, Trainium or GPU.

The deals so far:
- **Anthropic, Oct 2025:** up to 1M TPUs and "well over a gigawatt" in 2026, with Ironwood named in Google's launch materials.
- **Anthropic, Apr 2026:** a further "multiple gigawatts" of next-generation TPU capacity from 2027, about 3.5 GW according to a Broadcom filing as reported.
- **Meta (reported):** rents TPUs under a Feb 2026 deal, for training and possibly inference.
- **Apple (reported):** uses TPUs for pretraining, not reported for inference.

I found no OpenRouter provider that discloses running TPUs.

### Cited Findings
- **Official (Anthropic, 23 Oct 2025):** Anthropic will expand use of Google Cloud TPUs, with access to up to one million TPUs and "well over a gigawatt of capacity coming online in 2026". Press put the value in the "tens of billions". — [Anthropic: Expanding our use of Google Cloud TPUs and services](https://www.anthropic.com/news/expanding-our-use-of-google-cloud-tpus-and-services); [DCD](https://www.datacenterdynamics.com/en/news/google-and-anthropic-confirm-massive-1gw-cloud-deal-with-up-to-one-million-google-tpus/); [The Register](https://www.theregister.com/2025/10/23/google_anthropic_deal/)
- **Official (Google, 7 Nov 2025):** Anthropic's head of compute, James Bradbury, is quoted in the Ironwood launch post saying Ironwood's "improvements in both inference performance and training scalability" will help Anthropic scale while keeping Claude fast and reliable. The same post says Claude trains and serves on TPUs. — [Google Cloud blog](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads/)
- **Official (Anthropic, 6 Apr 2026):** a new agreement with Google and Broadcom for "multiple gigawatts of next-generation TPU capacity" expected online "starting in 2027", with the "vast majority" in the US. Anthropic "trains and runs Claude on AWS Trainium, Google TPUs, and NVIDIA GPUs". Amazon "remains its primary cloud provider and training partner". Run-rate revenue is above $30B, up from about $9B at the end of 2025. No split by chip and no TPU generation is given. — [Anthropic: Google and Broadcom partnership](https://www.anthropic.com/news/google-broadcom-partnership-compute)
- **Reporting:** a Broadcom SEC filing puts the April 2026 deal at about 3.5 GW. The generation is unconfirmed (it may not be Ironwood), and Broadcom is said to support development through at least 2031. — [heise](https://heise.de/-11247457); [ITPro](https://www.itpro.com/infrastructure/anthropic-pens-multi-gigawatt-tpu-deal-with-google-and-broadcom-as-claude-demand-picks-up)
- **Official (Anthropic, AWS):** Anthropic says it uses over one million Trainium2 chips to train and serve Claude (Project Rainier). An April 2026 expansion commits more than $100B over ten years to AWS, securing up to 5 GW of new capacity, including inference expansion in Asia and Europe. — [Anthropic: Anthropic and Amazon compute](https://www.anthropic.com/news/anthropic-amazon-compute) (details via search summary; the page was not fetched directly)
- **Status of the 2026 gigawatt:** I found no public confirmation, as of Dec 2026, of how much of the "well over 1 GW" of TPU capacity is actually online. — searches above; gap.
- **Meta (reporting, The Information via SiliconANGLE, 26 Feb 2026):** Meta agreed a multibillion-dollar, multi-year deal to rent Google Cloud TPUs for next-generation LLMs. It was also reported to be discussing outright purchases for its own data centres in 2027, with no agreement as of that report. Accounts differ on whether the use is training, inference or both. — [SiliconANGLE](https://siliconangle.com/2026/02/26/google-meta-reportedly-strike-new-multibillion-dollar-ai-chip-deal/); [Tom's Hardware (earlier report of talks)](https://www.tomshardware.com/tech-industry/billion-dollar-ai-chip-deal-between-google-and-meta-could-be-on-the-cards-would-involve-renting-google-cloud-tpus-next-year-outright-purchases-in-2027); [Dataconomy (frames it as training)](https://dataconomy.com/2026/02/27/meta-signs-multibillion-dollar-deal-to-rent-google-tpus-for-ai-training/)
- **Official (Q1 2026):** Google said TPUs lead in "performance, cost and power efficiency" for customers including Thinking Machines Lab, Hudson River Trading and Boston Dynamics. It said it "will begin to deliver TPUs to a select group of customers in their own data centers." — [blog.google Q1 2026](https://blog.google/company-news/inside-google/message-ceo/alphabet-earnings-q1-2026/)
  - Conflict: the Next '26 infrastructure post says Thinking Machine Labs uses "our NVIDIA-based infrastructure" for Tinker (2x faster training and serving). Its serving may therefore be on GPUs. — [Google Cloud blog: Next '26](https://cloud.google.com/blog/products/compute/ai-infrastructure-at-next26)
- **Apple (reporting, secondhand):** Google Cloud CEO Thomas Kurian reportedly said on the Q3 2026 call that Apple is scaling pretraining of its foundation models on the latest TPUs. A secondary source says Google cites nearly 100 TPU customers. This is pretraining, not inference. I did not verify it against the transcript. — [FourWeekMBA (aggregator)](https://fourweekmba.com/ai-apple-anthropic-use-google-tpus-as-inventory-hits-13-3b/); [Network World: Google has started selling TPUs but keeps most for itself](https://www.networkworld.com/article/4200864/google-has-started-selling-tpus-but-still-keeps-most-for-itself.html)
- **Other named TPU users (secondary or vendor):**
  - Safe Superintelligence, Midjourney and Salesforce. Midjourney is described as a production Ironwood user, which is unverified.
  - Lightricks says it expects Ironwood to support LTX-2 image and video inference; this is an official Google quote.
  - Essential AI, an official Google quote.
  - [Google Cloud blog, Nov 2025](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads/); [SemiAnalysis: TPUv7, Google takes a swing at the king](https://newsletter.semianalysis.com/p/tpuv7-google-takes-a-swing-at-the); [Tom's Hardware: custom AI ASIC state of play (May 2026)](https://www.tomshardware.com/tech-industry/semiconductors/custom-ai-asics-examined-from-broadcom-to-mtia)
- **OpenRouter:** no provider was found that advertises TPU-served inference. "Google Vertex" (about 41 models) and "Open Inference" are listed, without hardware disclosure. — [OpenRouter providers](https://openrouter.ai/providers); [OpenRouter: Open Inference](https://openrouter.ai/provider/open-inference)

### Inferences
- In practice, the only large-scale non-Google LLM inference on TPUs that is public is Claude. On OpenRouter, the only plausibly TPU-backed routes are Google's own (Gemini via Google Vertex / AI Studio, and possibly Gemma). This is my inference.
- For Claude, the inference mix across Trainium2 (more than 1M chips), TPU (up to 1M, ramping through 2026) and NVIDIA GPUs is undisclosed. Any per-request attribution has to be scenario-based.

### Gaps
- Claude inference share by chip family, and whether the 2026 TPU capacity is Ironwood, Trillium or mixed. Google's launch materials point to Ironwood, but Anthropic has not confirmed the generation split.
- Whether Meta actually serves Llama inference on TPUs.
- Whether Meta's outright-purchase talks closed.
- A verified Q3 2026 transcript quote on Apple.

## 4. Which Google Cloud regions offer v6e (Trillium) and v7 (Ironwood / TPU7x)?

### Takeaway
Google's public TPU regions page lists **TPU7x (Ironwood) only in us-central1** (zones us-central1-ai1a and us-central1-c). **v6e Trillium** is listed in seven regions: us-central1, us-east1, us-east5, us-south1, europe-west4, asia-northeast1 and southamerica-west1. These are customer-rentable zones. Google's internal Gemini serving fleet and capacity reserved for Anthropic may sit elsewhere and are not listed.

### Cited Findings
- **Official (Cloud TPU regions and zones, fetched 10 Dec 2026; the page showed no last-updated date):**

| TPU type | Zones listed |
|---|---|
| TPU7x (Ironwood) | us-central1-ai1a, us-central1-c |
| v6e (Trillium) | us-central1-b; us-east1-d; us-east5-a, us-east5-b; us-south1-ai1b; europe-west4-a; asia-northeast1-b; southamerica-west1-a |
| v5e | us-central1-a; us-south1-a; us-west1-c; us-west4-a; europe-west4-b |
| v5p | us-central1-a; us-east5-a; europe-west4-b |

  — [Cloud TPU regions and zones](https://docs.cloud.google.com/tpu/docs/regions-zones)
- **Official:** for Vertex Model Garden vLLM TPU, the default v6e quota is in europe-west4. — [Vertex AI: Use vLLM TPU](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/open-models/vllm/use-vllm-tpu)
- **Ironwood GA timing:** Google's 7 Nov 2025 post said GA "in the coming weeks". One search summary claimed GA came at Cloud Next 2026, which conflicts with that, and I could not confirm it. — [Google Cloud blog](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads/); [Techzine](https://www.techzine.eu/news/devices/136139/google-launches-long-awaited-ironwood-tpu-for-ai-inferencing)
- **TPU 8i / 8t:** no region list found. — [Google Cloud blog: Next '26](https://cloud.google.com/blog/products/compute/ai-infrastructure-at-next26)

### Inferences
- For public Ironwood, the grid mix should be modelled as us-central1, which is Iowa (Council Bluffs). If v6e is the assumption for open models or EU serving, europe-west4 (Netherlands) is the documented default for Model Garden TPU.
- The "ai1a/ai1b" zone suffixes look like dedicated AI-capacity zones. That is my inference and is not documented in what I read.

### Gaps
- No last-updated date on the regions page.
- No public map of internal Gemini-serving TPU sites.
- No public location for Anthropic's dedicated TPU capacity beyond "vast majority in the United States" for the 2027 deal.
- TPU 8i/8t regions are unknown.
