// Estimator core for calculator.html and lab/label.html: constants generated from the Python
// sources by scripts/sync_web_constants.py, then the calculation functions. Pure functions, no DOM.
// test_calculator_parity.py runs this file in Node and checks it against token_carbon.py.
// Loaded as a classic script, so its top-level names are visible to the page's own scripts.
// >>> BEGIN GENERATED CONSTANTS (scripts/sync_web_constants.py) >>>
const A=1.17e-06,BE=-0.0112,G=4.05e-05,LIFE=157680000,LIFE_LO=189216000,LIFE_HI=126144000,SRV_EMB_KG=5700,GPU_EMB_KG=164,INFRA_UP=[1.25,1.325,1.4],COVERAGE=[0.64,0.94];
const D_AW=0.203,D_C=0.00566,D_MIN_B=0.0,ML_REF_CTX=500.0,ML_FOLD_IN=0.75,KAPPA_MOE=3.5,KV_BETA=0.22;
const D_B_BAND=[16,256],D_FIT=[0.75,1.0,1.35],KAPPA_BAND=[0.7,1.0,1.45],FP4_PEN=[1.0,1.0,1.0];
const SERVICE_KEYS={"ai21":"AI21","aionlabs":"AionLabs","aion-labs":"AionLabs","akashml":"AkashML","alchemy":"Alchemy","alibaba":"Alibaba","alibaba cloud int.":"Alibaba","amazon bedrock":"Amazon Bedrock","amazon-bedrock":"Amazon Bedrock","amazon nova":"Amazon Nova","amazon-nova":"Amazon Nova","ambient":"Ambient","ant digital":"Ant Digital","antdigital":"Ant Digital","anthropic":"Anthropic","anyscale":"Anyscale","arcee ai":"Arcee AI","arcee-ai":"Arcee AI","assemblyai":"AssemblyAI","atlascloud":"AtlasCloud","atlas-cloud":"AtlasCloud","avian":"Avian","avian.io":"Avian","azure":"Azure","baidu":"Baidu","baidu qianfan":"Baidu","baseten":"BaseTen","black forest labs":"Black Forest Labs","black-forest-labs":"Black Forest Labs","celeris":"Celeris","cerebras":"Cerebras","chutes":"Chutes","cirrascale":"Cirrascale","clarifai":"Clarifai","claude platform on aws":"Claude Platform on AWS","claude-on-aws":"Claude Platform on AWS","cloudflare":"Cloudflare","cohere":"Cohere","confidential ai":"Confidential AI","confidential-ai":"Confidential AI","core42 compass":"Core42 Compass","coreweave":"CoreWeave","cosine":"Cosine","crucible":"Crucible","crusoe":"Crusoe","darkbloom":"Darkbloom","databricks":"Databricks","decart":"Decart","deepinfra":"DeepInfra","deepseek":"DeepSeek","deepgram":"Deepgram","dekallm":"DekaLLM","digitalocean":"DigitalOcean","doubleword":"Doubleword","elevenlabs":"ElevenLabs","fakeprovider":"FakeProvider","fake-provider":"FakeProvider","featherless":"Featherless","fireworks":"Fireworks","firstcoreai infraai by firstnet":"FirstCoreAI InfraAI by FirstNet","fish audio":"Fish Audio","fish-audio":"Fish Audio","friendli":"Friendli","gmicloud":"GMICloud","google":"Google","google vertex":"Google","google-vertex":"Google","google ai studio":"Google AI Studio","google-ai-studio":"Google AI Studio","greenpt":"GreenPT","groq":"Groq","heygen":"HeyGen","huawei cloud modelarts studio maas":"Huawei Cloud ModelArts Studio MaaS","hugging face inference providers":"Hugging Face Inference Providers","hyperbolic":"Hyperbolic","ibm watsonx.ai runtime":"IBM watsonx.ai Runtime","ionos ai model hub":"IONOS AI Model Hub","inception":"Inception","inceptron":"Inceptron","inferact vllm":"Inferact vLLM","inferact-vllm":"Inferact vLLM","inferencenet":"InferenceNet","inference.net":"InferenceNet","inference-net":"InferenceNet","infermatic":"Infermatic","inflection":"Inflection","inworld":"Inworld","io net":"Io Net","io.net":"Io Net","io-net":"Io Net","ionstream":"Ionstream","juice":"Juice","kt":"KT","kluster.ai":"Kluster.ai","krea":"Krea","lambda inference api":"Lambda Inference API","langchain":"LangChain","liquid":"Liquid","magalu cloud ai hub":"Magalu Cloud AI Hub","makora":"Makora","mancer 2":"Mancer 2","mancer":"Mancer 2","mara":"Mara","meta":"Meta","minimax":"Minimax","mistral":"Mistral","modal":"Modal","modelrun":"ModelRun","modelrun [by modular]":"ModelRun","modular":"Modular","moonshot ai":"Moonshot AI","moonshotai":"Moonshot AI","morph":"Morph","naver cloud clova studio":"NAVER Cloud CLOVA Studio","nvidia dgx cloud lepton":"NVIDIA DGX Cloud Lepton","near ai":"Near AI","near-ai":"Near AI","nebius":"Nebius","nebius token factory":"Nebius","neuralwatt":"Neuralwatt","nex agi":"Nex AGI","nex-agi":"Nex AGI","nextbit":"NextBit","novita":"Novita","novitaai":"Novita","nscale":"Nscale","nvidia":"Nvidia","ovhcloud ai endpoints":"OVHcloud AI Endpoints","ollama":"Ollama","openai":"OpenAI","openinference":"OpenInference","open inference":"OpenInference","open-inference":"OpenInference","oracle oci generative ai":"Oracle OCI Generative AI","ornn":"Ornn","parallel":"Parallel","parasail":"Parasail","pareto inference":"Pareto Inference","pareto-inference":"Pareto Inference","paretoalpha":"ParetoAlpha","pareto alpha":"ParetoAlpha","pareto-alpha":"ParetoAlpha","particle ai":"Particle AI","particle-ai":"Particle AI","pearl research":"Pearl Research","pearl-research":"Pearl Research","perceptron":"Perceptron","perplexity":"Perplexity","phala":"Phala","poolside":"Poolside","primalabs":"PrimaLabs","primeintellect":"PrimeIntellect","prime intellect":"PrimeIntellect","quiver":"Quiver","recraft":"Recraft","recursive":"Recursive","reflection":"Reflection","reka":"Reka","reka ai":"Reka","relace":"Relace","replicate":"Replicate","respan":"Respan","river":"River","runpod model apis":"Runpod Model APIs","runway":"Runway","sail research":"Sail Research","sail-research":"Sail Research","sakana ai":"Sakana AI","sakana":"Sakana AI","sakura ai engine":"Sakura AI Engine","sambanova":"SambaNova","sarvam token factory":"Sarvam Token Factory","scaledown":"ScaleDown","scaleway serverless":"Scaleway Serverless","scaleway generative apis · serverless":"Scaleway Serverless","seed":"Seed","siliconflow":"SiliconFlow","snowflake cortex ai":"Snowflake Cortex AI","sourceful":"Sourceful","speechify":"Speechify","stealth":"Stealth","stepfun":"StepFun","streamlake":"StreamLake","subquadratic":"Subquadratic","switchpoint":"Switchpoint","tencent":"Tencent","tencent cloud":"Tencent","tenstorrent":"Tenstorrent","thinking machines":"Thinking Machines","thinkingmachines":"Thinking Machines","tinfoil":"Tinfoil","together":"Together","typesafe":"TypeSafe","unbiased":"Unbiased","upstage":"Upstage","venice":"Venice","voyageai by mongodb":"VoyageAI by MongoDB","voyage ai by mongodb":"VoyageAI by MongoDB","voyageai":"VoyageAI by MongoDB","vultr serverless inference":"Vultr Serverless Inference","writer ai studio":"WRITER AI Studio","wafer":"Wafer","xiaomi":"Xiaomi","xinference model api (xinference.co)":"Xinference Model API (xinference.co)","yandex cloud ai studio":"Yandex Cloud AI Studio","z.ai":"Z.AI","z-ai":"Z.AI","fal model apis":"fal Model APIs","xai":"xAI","spacexsi":"xAI"};
const SPECIALIST_SERVICES={"AssemblyAI":"speech, transcription","Black Forest Labs":"image, video","Celeris":"decisions","Deepgram":"speech, transcription","HeyGen":"video, speech, decisions","LangChain":"decisions","Parallel":"decisions","Recraft":"image","Respan":"decisions","Runway":"video","Sourceful":"image","Speechify":"speech","TypeSafe":"decisions","VoyageAI by MongoDB":"embeddings, rerank"};
const SPECIALIST_MODELS={"alibaba/happyhorse-1.0":"video","alibaba/happyhorse-1.0-20260624":"video","alibaba/happyhorse-1.1":"video","alibaba/happyhorse-1.1-20260624":"video","alibaba/happywan":"video","alibaba/happywan-20261207":"video","alibaba/happywan-prime":"video","alibaba/happywan-prime-20261207":"video","alibaba/wan-3.0":"video","alibaba/wan-3.0-20260824":"video","alibaba/wan-3.0-prime":"video","alibaba/wan-3.0-prime-20260827":"video","amazon/rerank-v1":"rerank","amazon/rerank-v1-20261203":"rerank","amazon/titan-embed-image-v1":"embeddings","amazon/titan-embed-image-v1-20261026":"embeddings","amazon/titan-embed-text-v1":"embeddings","amazon/titan-embed-text-v1-20261026":"embeddings","amazon/titan-embed-text-v2":"embeddings","amazon/titan-embed-text-v2-20261026":"embeddings","antdigital/lingdt-decision-fast-1.0-20261126":"decisions","antdigital/lingdt-decision-fast-1.0:free":"decisions","assemblyai/assemblyai-tts-1":"speech","assemblyai/assemblyai-tts-1-1":"speech","assemblyai/assemblyai-tts-1-1-20261208":"speech","assemblyai/assemblyai-tts-1-20261028":"speech","assemblyai/universal-3-5-pro":"transcription","assemblyai/universal-3-5-pro-20260914":"transcription","assemblyai/universal-3-6-pro":"transcription","assemblyai/universal-3-6-pro-20261014":"transcription","baai/bge-base-en-v1.5":"embeddings","baai/bge-base-en-v1.5-20251117":"embeddings","baai/bge-large-en-v1.5":"embeddings","baai/bge-large-en-v1.5-20251117":"embeddings","baai/bge-m3":"embeddings","baai/bge-m3-20251117":"embeddings","baseten/bison-1":"decisions","baseten/bison-1-20261120":"decisions","baseten/elephant-1":"decisions","baseten/elephant-1-20261021":"decisions","baseten/groundhog-1":"decisions","baseten/groundhog-1-20261120":"decisions","baseten/joey-1":"decisions","baseten/joey-1-20261029":"decisions","baseten/mammoth-1":"decisions","baseten/mammoth-1-20261021":"decisions","black-forest-labs/flux-3-1-image":"image","black-forest-labs/flux-3-1-image-20261203":"image","black-forest-labs/flux-3-1-video":"video","black-forest-labs/flux-3-1-video-20261209":"video","black-forest-labs/flux-3-image":"image","black-forest-labs/flux-3-image-20261001":"image","black-forest-labs/flux-3-image-klein":"image","black-forest-labs/flux-3-image-klein-20261015":"image","black-forest-labs/flux-3-video":"video","black-forest-labs/flux-3-video-20260804":"video","black-forest-labs/flux-video-edit":"video","black-forest-labs/flux-video-edit-20260910":"video","black-forest-labs/flux-video-upscale":"video","black-forest-labs/flux-video-upscale-20260819":"video","black-forest-labs/flux.2-flex":"image","black-forest-labs/flux.2-klein-4b":"image","black-forest-labs/flux.2-max":"image","black-forest-labs/flux.2-pro":"image","bytedance-seed/seed-audio-1-0":"speech","bytedance-seed/seed-audio-1-0-20260630":"speech","bytedance-seed/seed-audio-1-5":"speech","bytedance-seed/seed-audio-1-5-20261128":"speech","bytedance-seed/seed-tts-3-0":"speech","bytedance-seed/seed-tts-3-0-20261125":"speech","bytedance-seed/seedream-4.5":"image","bytedance-seed/seedream-4.5-20251203":"image","bytedance-seed/seedream-5-0-flash":"image","bytedance-seed/seedream-5-0-flash-20261001":"image","bytedance-seed/seedream-5-0-lite":"image","bytedance-seed/seedream-5-0-lite-20260812":"image","bytedance-seed/seedream-5-0-pro":"image","bytedance-seed/seedream-5-0-pro-20260812":"image","bytedance-seed/seedream-5-5":"image","bytedance-seed/seedream-5-5-20261112":"image","bytedance/seedance-2.0":"video","bytedance/seedance-2.0-20260414":"video","bytedance/seedance-2.0-fast":"video","bytedance/seedance-2.0-fast-20260414":"video","bytedance/seedance-2.0-mini":"video","bytedance/seedance-2.0-mini-20260811":"video","bytedance/seedance-2.5":"video","bytedance/seedance-2.5-20260807":"video","bytedance/seedance-2.5-flash":"video","bytedance/seedance-2.5-flash-20261115":"video","bytedance/seedance-2.6":"video","bytedance/seedance-2.6-20261218":"video","bytedance/seedance-2.6-flash":"video","bytedance/seedance-2.6-flash-20261222":"video","canopylabs/orpheus-3b-0.1-ft":"speech","celeris/celeris-1.1-decision":"decisions","celeris/celeris-1.1-decision-20261203":"decisions","cloudflare/clairic":"decisions","cloudflare/clairic-20261029":"decisions","cloudflare/clef":"decisions","cloudflare/clef-2":"decisions","cloudflare/clef-2-20261211":"decisions","cloudflare/clef-flash":"decisions","cloudflare/clef-omni":"decisions","cloudflare/clef-omni-20261009":"decisions","cohere/embed-5-fast":"embeddings","cohere/embed-5-fast-20261029":"embeddings","cohere/embed-5-pro":"embeddings","cohere/embed-5-pro-20261029":"embeddings","cohere/embed-english-v3.0":"embeddings","cohere/embed-english-v3.0-20261203":"embeddings","cohere/embed-multilingual-v3.0":"embeddings","cohere/embed-multilingual-v3.0-20261203":"embeddings","cohere/embed-v4":"embeddings","cohere/embed-v4.0":"embeddings","cohere/rerank-4-fast":"rerank","cohere/rerank-4-pro":"rerank","cohere/rerank-5-fast":"rerank","cohere/rerank-5-fast-20261028":"rerank","cohere/rerank-5-pro":"rerank","cohere/rerank-5-pro-20261028":"rerank","cohere/rerank-v3.5":"rerank","cohere/transcribe-2":"transcription","cohere/transcribe-2-20261207":"transcription","cohere/transcribe-2-nano":"transcription","cohere/transcribe-2-nano-20261207":"transcription","deepgram/aura-2":"speech","deepgram/aura-2-20260716":"speech","deepgram/flux-tts":"speech","deepgram/flux-tts-20260812":"speech","deepgram/nova-3":"transcription","deepgram/nova-3-20260714":"transcription","elevenlabs/eleven-flash-v2":"speech","elevenlabs/eleven-flash-v2-20260930":"speech","elevenlabs/eleven-flash-v2.5":"speech","elevenlabs/eleven-flash-v2.5-20260930":"speech","elevenlabs/eleven-multilingual-v2":"speech","elevenlabs/eleven-multilingual-v2-20260930":"speech","elevenlabs/eleven-turbo-v2":"speech","elevenlabs/eleven-turbo-v2-20260930":"speech","elevenlabs/eleven-turbo-v2.5":"speech","elevenlabs/eleven-turbo-v2.5-20260930":"speech","elevenlabs/eleven-v3":"speech","elevenlabs/eleven-v3-20260930":"speech","elevenlabs/eleven-v3-conversational":"speech","elevenlabs/eleven-v3-conversational-20260930":"speech","elevenlabs/eleven-v4":"speech","elevenlabs/eleven-v4-20260930":"speech","elevenlabs/eleven-v4-turbo":"speech","elevenlabs/eleven-v4-turbo-20260930":"speech","elevenlabs/scribe-v2":"transcription","elevenlabs/scribe-v2-20260929":"transcription","elevenlabs/scribe-v2-medical":"transcription","elevenlabs/scribe-v2-medical-20260929":"transcription","elevenlabs/scribe-v3":"transcription","elevenlabs/scribe-v3-20261110":"transcription","fish-audio/drama-3":"speech","fish-audio/drama-3-20261013":"speech","fish-audio/s1":"speech","fish-audio/s1-20260729":"speech","fish-audio/s2-pro":"speech","fish-audio/s2-pro-20260729":"speech","fish-audio/s2.1-pro":"speech","fish-audio/s2.1-pro-20260729":"speech","fish-audio/s2.1-pro-free-20260729":"speech","fish-audio/s2.1-pro-free:free":"speech","fish-audio/s3-pro":"speech","fish-audio/s3-pro-20261202":"speech","fish-audio/s3-pro:free":"speech","fish-audio/transcribe-1":"transcription","fish-audio/transcribe-1-20260729":"transcription","fish-audio/transcribe-1-pro":"transcription","fish-audio/transcribe-1-pro-20260924":"transcription","fish-audio/transcribe-2-pro-20261202":"transcription","fish-audio/transcribe-2-pro:free":"transcription","google/chirp-3":"transcription","google/gemini-2.5-flash-tts":"speech","google/gemini-2.5-pro-tts":"speech","google/gemini-3.1-flash-tts-preview":"speech","google/gemini-3.5-transcribe":"transcription","google/gemini-3.5-transcribe-20260827":"transcription","google/gemini-3.8-flash-lite-tts":"speech","google/gemini-3.8-flash-lite-tts-20260922":"speech","google/gemini-3.8-flash-tts":"speech","google/gemini-3.8-flash-tts-20260922":"speech","google/gemini-decision-1":"decisions","google/gemini-decision-1-20261111":"decisions","google/gemini-decision-2":"decisions","google/gemini-decision-2-20261215":"decisions","google/gemini-embedding-001":"embeddings","google/gemini-embedding-001:batch":"embeddings","google/gemini-embedding-2":"embeddings","google/gemini-embedding-2-preview":"embeddings","google/gemini-embedding-2:batch":"embeddings","google/veo-3.1":"video","google/veo-3.1-20260320":"video","google/veo-3.1-fast":"video","google/veo-3.1-fast-20260320":"video","google/veo-3.1-lite":"video","google/veo-3.1-lite-20260331":"video","hexgrad/kokoro-82m":"speech","heygen/avatar-iv":"video","heygen/avatar-iv-20260625":"video","heygen/heygen-avatar-6":"video","heygen/heygen-avatar-6-20261117":"video","heygen/heygen-avatar-6-turbo":"video","heygen/heygen-avatar-6-turbo-20261117":"video","heygen/heygen-decision-1":"decisions","heygen/heygen-decision-1-20261112":"decisions","heygen/heygen-decision-1-turbo":"decisions","heygen/heygen-decision-1-turbo-20261112":"decisions","heygen/heygen-video-1":"video","heygen/heygen-video-1-20260930":"video","heygen/heygen-voice-1":"speech","heygen/heygen-voice-1-20261009":"speech","heygen/heygen-voice-1-turbo":"speech","heygen/heygen-voice-1-turbo-20261009":"speech","heygen/heygen-voice-1-turbo:free":"speech","intfloat/e5-base-v2":"embeddings","intfloat/e5-base-v2-20251117":"embeddings","intfloat/e5-large-v2":"embeddings","intfloat/e5-large-v2-20251117":"embeddings","intfloat/multilingual-e5-large":"embeddings","intfloat/multilingual-e5-large-20251117":"embeddings","inworld/inworld-stt-1.5":"transcription","inworld/inworld-stt-1.5-20261222":"transcription","inworld/inworld-tts-2":"speech","inworld/inworld-tts-2-20261222":"speech","inworld/inworld-tts-2-flash":"speech","inworld/inworld-tts-2-flash-20261222":"speech","jaredpalmer/kev-4b":"decisions","jaredpalmer/kev-4b-20260924":"decisions","krea/k3-edit":"image","krea/k3-edit-20260914":"image","krea/krea-2-large":"image","krea/krea-2-large-20260720":"image","krea/krea-2-medium":"image","krea/krea-2-medium-20260720":"image","krea/krea-2-medium-turbo":"image","krea/krea-2-medium-turbo-20260720":"image","langchain/raven-1-20261208":"decisions","langchain/raven-1:free":"decisions","levanto/sage2":"decisions","levanto/sage2-20261209":"decisions","liquid/d1-ultra":"decisions","liquid/d1-ultra-20261015":"decisions","liquid/d1.2":"decisions","liquid/d1.2-20261116":"decisions","liquid/d1.3":"decisions","liquid/d1.3-20261210":"decisions","liquid/d1.3-ultra":"decisions","liquid/d1.3-ultra-20261130":"decisions","meta/muse-image":"image","meta/muse-image-1.0-eval-20260824":"image","meta/muse-image-2":"image","meta/muse-image-2-20261216":"image","meta/muse-video-2":"video","meta/muse-video-2-20261216":"video","meta/muse-voice-transcribe-1.0":"transcription","meta/muse-voice-transcribe-1.0-20260903":"transcription","microsoft/azure-llm-speech":"transcription","microsoft/azure-llm-speech-20261202":"transcription","microsoft/mai-image-2.6":"image","microsoft/mai-image-2.6-20260904":"image","microsoft/mai-image-2.6-flash":"image","microsoft/mai-image-2.6-flash-20260904":"image","microsoft/mai-image-2.7":"image","microsoft/mai-image-2.7-20261117":"image","microsoft/mai-image-2.7-flash":"image","microsoft/mai-image-2.7-flash-20261117":"image","microsoft/mai-transcribe-2":"transcription","microsoft/mai-transcribe-2-20260903":"transcription","microsoft/mai-transcribe-2.5":"transcription","microsoft/mai-transcribe-2.5-20261203":"transcription","microsoft/mai-voice-2":"speech","microsoft/mai-voice-2-flash":"speech","microsoft/mai-voice-2-flash-20260723":"speech","microsoft/mai-voice-2.1":"speech","microsoft/mai-voice-2.1-20261001":"speech","microsoft/mai-voice-2.1-flash":"speech","microsoft/mai-voice-2.1-flash-20261001":"speech","microsoft/microsoft-decision-1":"decisions","microsoft/microsoft-decision-1-20261009":"decisions","microsoft/microsoft-decision-1.1":"decisions","microsoft/microsoft-decision-1.1-20261117":"decisions","minimax/hailuo-03-20260730":"video","minimax/hailuo-2.3":"video","minimax/hailuo-2.3-20260420":"video","minimax/hailuo-3":"video","minimax/hailuo-3-max":"video","minimax/hailuo-3-max-20260901":"video","minimax/minimax-h3-image":"image","minimax/minimax-h3-image-20261110":"image","minimax/minimax-h3-image-highspeed":"image","minimax/minimax-h3-image-highspeed-20261110":"image","minimax/speech-2.8-hd":"speech","minimax/speech-2.8-hd-20260716":"speech","minimax/speech-2.8-turbo":"speech","minimax/speech-2.8-turbo-20260716":"speech","mistralai/codestral-embed-2505":"embeddings","mistralai/mistral-embed-2312":"embeddings","mistralai/voxtral-mini-3b-2507":"transcription","mistralai/voxtral-mini-3b-2507-20260813":"transcription","mistralai/voxtral-mini-transcribe":"transcription","mistralai/voxtral-mini-transcribe-2602":"transcription","mistralai/voxtral-mini-transcribe-3-0":"transcription","mistralai/voxtral-mini-transcribe-3-0-20261020":"transcription","mistralai/voxtral-mini-transcribe-3-0:batch":"transcription","mistralai/voxtral-mini-transcribe-3-1":"transcription","mistralai/voxtral-mini-transcribe-3-1-20261221":"transcription","mistralai/voxtral-mini-transcribe-3-1:batch":"transcription","mistralai/voxtral-mini-tts-2603":"speech","mistralai/voxtral-mini-tts-3-0":"speech","mistralai/voxtral-mini-tts-3-0-20261020":"speech","mistralai/voxtral-mini-tts-3-1":"speech","mistralai/voxtral-mini-tts-3-1-20261221":"speech","mistralai/voxtral-small-24b-2507-stt":"transcription","mistralai/voxtral-small-24b-2507-stt-20260813":"transcription","mistralai/voxtral-small-transcribe-3-0":"transcription","mistralai/voxtral-small-transcribe-3-0-20261020":"transcription","mistralai/voxtral-small-transcribe-3-0:batch":"transcription","mistralai/voxtral-small-transcribe-3-1":"transcription","mistralai/voxtral-small-transcribe-3-1-20261221":"transcription","mistralai/voxtral-small-transcribe-3-1:batch":"transcription","mongodb/rerank-2.5":"rerank","mongodb/rerank-2.5-lite":"rerank","mongodb/rerank-3":"rerank","mongodb/rerank-3-lite":"rerank","mongodb/voyage-4":"embeddings","mongodb/voyage-4-large":"embeddings","mongodb/voyage-4-lite":"embeddings","mongodb/voyage-code-4":"embeddings","mongodb/voyage-multimodal-3.5":"embeddings","moondream/parakeet-ultra":"transcription","moondream/parakeet-ultra-20261102":"transcription","morph/prism":"decisions","morph/prism-20261205":"decisions","morph/reflex":"decisions","morph/reflex-20261103":"decisions","nace-ai/drex-max-v2":"decisions","nace-ai/drex-max-v2-20261214":"decisions","nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b":"transcription","nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b-20260813":"transcription","nvidia/nemotron-3.5-decision-8b":"decisions","nvidia/nemotron-3.5-decision-8b-20261208":"decisions","nvidia/nemotron-3.5-embed-1b":"embeddings","nvidia/nemotron-3.5-embed-1b-20261021":"embeddings","nvidia/nemotron-3.5-embed-8b-20261021":"embeddings","nvidia/nemotron-3.5-embed-8b:free":"embeddings","nvidia/nemotron-3.5-rerank-8b":"rerank","nvidia/nemotron-3.5-rerank-8b-20261021":"rerank","nvidia/nemotron-3.5-transcribe":"transcription","nvidia/nemotron-3.5-transcribe-20261028":"transcription","nvidia/parakeet-tdt-0.6b-v3":"transcription","openai/gpt-4o-mini-transcribe":"transcription","openai/gpt-4o-transcribe":"transcription","openai/gpt-6-luna-decisions":"decisions","openai/gpt-6-luna-decisions-20261006":"decisions","openai/gpt-image-2":"image","openai/gpt-image-2.5-flare":"image","openai/gpt-image-2.5-flare-20260908":"image","openai/gpt-image-2.5-flare:batch":"image","openai/gpt-image-2.5-sunburst":"image","openai/gpt-image-2.5-sunburst-20260908":"image","openai/gpt-image-2.5-sunburst:batch":"image","openai/gpt-image-2.6-flare":"image","openai/gpt-image-2.6-flare-20261104":"image","openai/gpt-image-2.6-flare:batch":"image","openai/gpt-image-2.6-sunburst":"image","openai/gpt-image-2.6-sunburst-20261104":"image","openai/gpt-image-2.6-sunburst:batch":"image","openai/gpt-transcribe":"transcription","openai/gpt-transcribe-20260805":"transcription","openai/text-embedding-3-large":"embeddings","openai/text-embedding-3-large:batch":"embeddings","openai/text-embedding-3-small":"embeddings","openai/text-embedding-3-small:batch":"embeddings","openai/text-embedding-ada-002":"embeddings","openai/text-embedding-ada-002:batch":"embeddings","openai/whisper-1":"transcription","openai/whisper-large-v3":"transcription","openai/whisper-large-v3-turbo":"transcription","parallel/decisions-fast":"decisions","parallel/decisions-fast-20261106":"decisions","perplexity/guardian-1-decider":"decisions","perplexity/guardian-1-decider-20261216":"decisions","perplexity/pplx-decider-flash-v1.3-20261112":"decisions","perplexity/pplx-decider-flash-v1.3:free":"decisions","perplexity/pplx-decider-v1.2":"decisions","perplexity/pplx-decider-v1.2-20261016":"decisions","perplexity/pplx-decider-v1.3-20261112":"decisions","perplexity/pplx-decider-v1.3:free":"decisions","perplexity/pplx-embed-v1-0.6b":"embeddings","perplexity/pplx-embed-v1-4b":"embeddings","perplexity/pplx-embed-v2-context-0.6b":"embeddings","perplexity/pplx-embed-v2-context-0.6b-20261120":"embeddings","perplexity/pplx-embed-v2-context-9b":"embeddings","perplexity/pplx-embed-v2-context-9b-20261120":"embeddings","qwen/qwen-audio-3.0-tts-flash":"speech","qwen/qwen-audio-3.0-tts-flash-20260723":"speech","qwen/qwen-audio-3.0-tts-plus":"speech","qwen/qwen-audio-3.0-tts-plus-20260723":"speech","qwen/qwen-audio-3.1-asr-flash":"transcription","qwen/qwen-audio-3.1-asr-flash-20261207":"transcription","qwen/qwen-audio-3.1-asr-flash-filetrans":"transcription","qwen/qwen-audio-3.1-asr-flash-filetrans-20261207":"transcription","qwen/qwen-audio-3.1-tts-flash":"speech","qwen/qwen-audio-3.1-tts-flash-20261202":"speech","qwen/qwen-audio-3.1-tts-next":"speech","qwen/qwen-audio-3.1-tts-next-20261207":"speech","qwen/qwen-audio-3.1-tts-plus":"speech","qwen/qwen-audio-3.1-tts-plus-20261202":"speech","qwen/qwen-image-2.1-pro":"image","qwen/qwen-image-2.1-pro-20261016":"image","qwen/qwen-image-2.1-turbo":"image","qwen/qwen-image-2.1-turbo-20261016":"image","qwen/qwen-image-3":"image","qwen/qwen-image-3-20260805":"image","qwen/qwen-image-3-pro":"image","qwen/qwen-image-3-pro-20260805":"image","qwen/qwen3-asr-0.6b":"transcription","qwen/qwen3-asr-0.6b-20260813":"transcription","qwen/qwen3-asr-1.7b":"transcription","qwen/qwen3-asr-1.7b-20260813":"transcription","qwen/qwen3-embedding-4b":"embeddings","qwen/qwen3-embedding-8b":"embeddings","qwen/qwen3-reranker-0.6b":"rerank","qwen/qwen3-reranker-8b":"rerank","qwen/qwen3-tts-1.7b":"speech","recraft/recraft-v2":"image","recraft/recraft-v2-20261203":"image","recraft/recraft-v3":"image","recraft/recraft-v3-20260413":"image","recraft/recraft-v4":"image","recraft/recraft-v4-20260413":"image","recraft/recraft-v4-pro":"image","recraft/recraft-v4-pro-20260413":"image","recraft/recraft-v4-pro-vector":"image","recraft/recraft-v4-pro-vector-20260514":"image","recraft/recraft-v4-styles":"image","recraft/recraft-v4-styles-20260826":"image","recraft/recraft-v4-styles-pro":"image","recraft/recraft-v4-styles-pro-20260826":"image","recraft/recraft-v4-styles-pro-vector":"image","recraft/recraft-v4-styles-pro-vector-20260826":"image","recraft/recraft-v4-styles-vector":"image","recraft/recraft-v4-styles-vector-20260826":"image","recraft/recraft-v4-vector":"image","recraft/recraft-v4-vector-20260514":"image","recraft/recraft-v4.1":"image","recraft/recraft-v4.1-20260514":"image","recraft/recraft-v4.1-flash":"image","recraft/recraft-v4.1-flash-20260923":"image","recraft/recraft-v4.1-flash-v2":"image","recraft/recraft-v4.1-flash-v2-20261113":"image","recraft/recraft-v4.1-pro":"image","recraft/recraft-v4.1-pro-20260514":"image","recraft/recraft-v4.1-pro-vector":"image","recraft/recraft-v4.1-pro-vector-20260514":"image","recraft/recraft-v4.1-utility":"image","recraft/recraft-v4.1-utility-20260514":"image","recraft/recraft-v4.1-utility-pro":"image","recraft/recraft-v4.1-utility-pro-20260514":"image","recraft/recraft-v4.1-vector":"image","recraft/recraft-v4.1-vector-20260514":"image","recraft/remove-background":"image","recraft/remove-background-20261203":"image","resembleai/chatterbox-multilingual":"speech","resembleai/chatterbox-multilingual-20261222":"speech","resembleai/chatterbox-turbo":"speech","resembleai/chatterbox-turbo-20261222":"speech","respan/span-01":"decisions","respan/span-01-20260925":"decisions","respan/span-01-lite":"decisions","respan/span-01-lite-20260925":"decisions","respan/span-01-lite:free":"decisions","respan/span-02":"decisions","respan/span-02-20261015":"decisions","runway/aleph-2":"video","runway/aleph-2-20260729":"video","runway/gen-4.5":"video","runway/gen-4.5-20260729":"video","scaledown/classify-1":"decisions","scaledown/classify-1-20260928":"decisions","sentence-transformers/all-minilm-l12-v2":"embeddings","sentence-transformers/all-minilm-l12-v2-20251117":"embeddings","sentence-transformers/all-minilm-l6-v2":"embeddings","sentence-transformers/all-minilm-l6-v2-20251117":"embeddings","sentence-transformers/all-mpnet-base-v2":"embeddings","sentence-transformers/all-mpnet-base-v2-20251117":"embeddings","sentence-transformers/multi-qa-mpnet-base-dot-v1":"embeddings","sentence-transformers/multi-qa-mpnet-base-dot-v1-20251117":"embeddings","sentence-transformers/paraphrase-minilm-l6-v2":"embeddings","sentence-transformers/paraphrase-minilm-l6-v2-20251117":"embeddings","sesame/csm-1b":"speech","sourceful/riverflow-v2-fast":"image","sourceful/riverflow-v2-fast-20260130":"image","sourceful/riverflow-v2-pro":"image","sourceful/riverflow-v2-pro-20260130":"image","sourceful/riverflow-v2.5-fast":"image","sourceful/riverflow-v2.5-fast-20260605":"image","sourceful/riverflow-v2.5-pro":"image","sourceful/riverflow-v2.5-pro-20260605":"image","sourceful/riverflow-v2.6-pro":"image","sourceful/riverflow-v2.6-pro-20261029":"image","sourceful/riverflow-v2.7-pro":"image","sourceful/riverflow-v2.7-pro-20261222":"image","speechify/simba-3.5":"speech","speechify/simba-3.5-20261111":"speech","stepfun/stepaudio-3-asr-max":"transcription","stepfun/stepaudio-3-asr-max-20261208":"transcription","stepfun/stepaudio-3-tts":"speech","stepfun/stepaudio-3-tts-20261208":"speech","subquadratic/subq-snap-1.3":"decisions","subquadratic/subq-snap-1.3-20261216":"decisions","tbc/mischief-1":"video","tbc/mischief-1-20261023":"video","tbc/mischief-2":"video","tbc/mischief-2-20261221":"video","tencent/hy-image-v3.5-preview":"image","tencent/hy-image-v3.5-preview-20260922":"image","tencent/hy-world-2.1-panorama":"image","tencent/hy-world-2.1-panorama-20261112":"image","thenlper/gte-base":"embeddings","thenlper/gte-base-20251117":"embeddings","thenlper/gte-large":"embeddings","thenlper/gte-large-20251117":"embeddings","typesafe/jev-1.13":"decisions","typesafe/jev-1.13-20260917":"decisions","typesafe/jev-1.14":"decisions","typesafe/jev-1.14-20261014":"decisions","typesafe/jev-1.16":"decisions","typesafe/jev-1.16-20261216":"decisions","upstage/solar-decide":"decisions","upstage/solar-decide-20260928":"decisions","upstage/solar-decide-flash":"decisions","upstage/solar-decide-flash-20261008":"decisions","voyageai/rerank-2.5-20260727":"rerank","voyageai/rerank-2.5-lite-20260727":"rerank","voyageai/rerank-3-20260930":"rerank","voyageai/rerank-3-lite-20260930":"rerank","voyageai/voyage-4-20260727":"embeddings","voyageai/voyage-4-large-20260727":"embeddings","voyageai/voyage-4-lite-20260727":"embeddings","voyageai/voyage-code-4-20260812":"embeddings","voyageai/voyage-multimodal-3.5-20260727":"embeddings","x-ai/grok-imagine-image-2.0":"image","x-ai/grok-imagine-image-2.0-20260811":"image","x-ai/grok-imagine-image-2.0:batch":"image","x-ai/grok-imagine-video":"video","x-ai/grok-imagine-video-1.5":"video","x-ai/grok-imagine-video-1.5-20260719":"video","x-ai/grok-imagine-video-1.5-lite":"video","x-ai/grok-imagine-video-1.5-lite-20261001":"video","x-ai/grok-imagine-video-20260512":"video","x-ai/grok-stt-2.0":"transcription","x-ai/grok-stt-2.0-20260918":"transcription","x-ai/grok-voice-tts-1.0":"speech","~google/gemini-decision-latest":"decisions","~liquid/d1-latest":"decisions","~liquid/d1-ultra-latest":"decisions","~perplexity/guardian-decider-latest":"decisions","~perplexity/pplx-decider-flash-latest":"decisions","~perplexity/pplx-decider-flash-latest:free":"decisions","~perplexity/pplx-decider-latest":"decisions","~perplexity/pplx-decider-latest:free":"decisions","~typesafe/jev-latest":"decisions","typesafe/jev-router":"routing","openrouter/auto":"routing","openrouter/auto-code":"routing","openrouter/auto-beta":"routing","openrouter/free":"routing"};
const ROUTE_SUFFIXES=[":exacto",":extended",":floor",":free",":nitro",":online",":thinking"];
const SERVER_PROFILES={"b200-llama2-70b-offline":{"active":70,"batch":256,"bits":4,"cap_w":null,"gpu":"b200","mode":"Offline","model":"meta-llama/llama-2-70b","output":290,"output_tps":122142.63501,"prompt":500,"total":70,"watts":10488.0},"b200-llama2-70b-server":{"active":70,"batch":256,"bits":4,"cap_w":null,"gpu":"b200","mode":"Server","model":"meta-llama/llama-2-70b","output":290,"output_tps":117215.003906,"prompt":500,"total":70,"watts":10488.0},"b200-llama3.1-405b-offline":{"active":405,"batch":256,"bits":4,"cap_w":null,"gpu":"b200","mode":"Offline","model":"meta-llama/llama-3.1-405b-instruct","output":650,"output_tps":1941.203599,"prompt":8192,"total":405,"watts":10488.0},"b200-llama3.1-405b-server":{"active":405,"batch":256,"bits":4,"cap_w":null,"gpu":"b200","mode":"Server","model":"meta-llama/llama-3.1-405b-instruct","output":650,"output_tps":1131.566318,"prompt":8192,"total":405,"watts":10488.0},"b200-llama3.1-8b-offline":{"active":8,"batch":256,"bits":4,"cap_w":null,"gpu":"b200","mode":"Offline","model":"meta-llama/llama-3.1-8b-instruct","output":120,"output_tps":200360.552537,"prompt":750,"total":8,"watts":10488.0},"b200-llama3.1-8b-server":{"active":8,"batch":256,"bits":4,"cap_w":null,"gpu":"b200","mode":"Server","model":"meta-llama/llama-3.1-8b-instruct","output":120,"output_tps":199213.117639,"prompt":750,"total":8,"watts":10488.0},"h100-llama2-70b-offline":{"active":70,"batch":256,"bits":8,"cap_w":450,"gpu":"h100","mode":"Offline","model":"meta-llama/llama-2-70b","output":290,"output_tps":27275.90642,"prompt":500,"total":70,"watts":6060.0},"h100-llama2-70b-server":{"active":70,"batch":256,"bits":8,"cap_w":450,"gpu":"h100","mode":"Server","model":"meta-llama/llama-2-70b","output":290,"output_tps":26375.61121,"prompt":500,"total":70,"watts":6060.0},"h100_nvl-llama2-70b-interactive-offline":{"active":70,"batch":64,"bits":8,"cap_w":null,"gpu":"h100_nvl","mode":"Offline","model":"meta-llama/llama-2-70b","output":290,"output_tps":28614.201576,"prompt":500,"total":70,"watts":4915.200000000001},"h100_nvl-llama2-70b-interactive-server":{"active":70,"batch":64,"bits":8,"cap_w":null,"gpu":"h100_nvl","mode":"Server","model":"meta-llama/llama-2-70b","output":290,"output_tps":15210.238061,"prompt":500,"total":70,"watts":4915.200000000001},"h100_nvl-llama2-70b-offline":{"active":70,"batch":256,"bits":8,"cap_w":null,"gpu":"h100_nvl","mode":"Offline","model":"meta-llama/llama-2-70b","output":290,"output_tps":28921.47787,"prompt":500,"total":70,"watts":4915.200000000001},"h100_nvl-llama2-70b-server":{"active":70,"batch":256,"bits":8,"cap_w":null,"gpu":"h100_nvl","mode":"Server","model":"meta-llama/llama-2-70b","output":290,"output_tps":27472.126243,"prompt":500,"total":70,"watts":4915.200000000001},"h100_nvl-mixtral-8x7b-offline":{"active":12.9,"batch":256,"bits":8,"cap_w":null,"gpu":"h100_nvl","mode":"Offline","model":"mistralai/mixtral-8x7b-instruct","output":145,"output_tps":51184.553488,"prompt":500,"total":46.7,"watts":4915.200000000001},"h100_nvl-mixtral-8x7b-server":{"active":12.9,"batch":256,"bits":8,"cap_w":null,"gpu":"h100_nvl","mode":"Server","model":"mistralai/mixtral-8x7b-instruct","output":145,"output_tps":49168.744596,"prompt":500,"total":46.7,"watts":4915.200000000001},"h200-llama2-70b-offline":{"active":70,"batch":256,"bits":8,"cap_w":500,"gpu":"h200","mode":"Offline","model":"meta-llama/llama-2-70b","output":290,"output_tps":32750.918205,"prompt":500,"total":70,"watts":6600.0},"h200-llama2-70b-server":{"active":70,"batch":256,"bits":8,"cap_w":500,"gpu":"h200","mode":"Server","model":"meta-llama/llama-2-70b","output":290,"output_tps":31995.650956,"prompt":500,"total":70,"watts":6600.0},"h200-mixtral-8x7b-offline":{"active":12.9,"batch":256,"bits":8,"cap_w":500,"gpu":"h200","mode":"Offline","model":"mistralai/mixtral-8x7b-instruct","output":145,"output_tps":48036.783913,"prompt":500,"total":46.7,"watts":6600.0},"h200-mixtral-8x7b-server":{"active":12.9,"batch":256,"bits":8,"cap_w":500,"gpu":"h200","mode":"Server","model":"mistralai/mixtral-8x7b-instruct","output":145,"output_tps":48403.464794,"prompt":500,"total":46.7,"watts":6600.0}};
const ENERGY_METHODS={"server_ac":"Measured server power and throughput","server_rate":"Measured throughput with modelled server power","server_forecast":"Experimental benchmark throughput","tier1_empirical_exact":"Matched InferenceX benchmark","tier2_empirical_scaled":"Hardware-scaled InferenceX benchmark","tier3_arch_interpolated":"Similar architecture benchmark","tier3_moe_routing_physics":"Modelled expert routing","tier3_moe_routing_large_ep":"Modelled fleet expert routing","tier4_parametric_hw":"Hardware and model estimate","tier5_parametric_h100_fallback":"Hardware proxy estimate"},SERVER_SPREAD={"server_forecast":2.0,"server_rate":1.25,"server_ac":1.0};
const REGIMES={"single_node":[64,[16,256]],"interactive":[8,[2,32]],"single_stream":[1,[1,4]],"agentic_single_stream":[1,[1,2]],"large_ep":[4096,[1024,16384]]},AGENTIC_HOST=[1.063,1.313,3.127],UNSHARED_LOAD=[0.65,1.0,1.6];
const QBYTES={"4":0.53,"6":0.75,"8":1.0,"16":2.0,"32":4.0};
const PRE_WH_B=7.9e-07,MFU=[0.65,0.5,0.35],CREAD=[0.02,0.05,0.1];
const IDLE=[1.0,1.11,1.25],IT_RATIO=[1.35,1.599,1.858],SRV_SLOPE=1.35,SRV_BASE_W=1200.0;
const LOAD_SCENARIOS=[["busy","Busy benchmark servers",0.098,0.69,"21 benchmark runs at full load, 6 systems"],["moderate","20 users on an H100 server",1.2,3.7,"one 8-GPU H100 server with 20 steady users, 8 runs"],["light","Quiet H100 server",4.1,30.0,"three pooled bins at 30 or more output tokens/s, 117 hours on the same server"]],LOAD_NOTE="Illustrative: ranges of meter readings on a few NVIDIA servers, applied to this estimate. We can't say how likely each one is, and together they are not an uncertainty range. Electricity only. Nearly idle servers use far more per token.";
const PUE_CLS={"hyperscaler":[1.06,1.12,1.2],"ai_factory":[1.1,1.18,1.3],"neocloud_colo":[1.15,1.25,1.4],"chinese_hyperscale":[1.18,1.22,1.26],"retail_colo":[1.3,1.45,1.54]};
const PUE_DEF=[1.1,1.25,1.54];
const SIZE_CONTEXT={"gqa_moe":45000.0,"dense":35000.0},SIZE_KV={"gqa_moe":[65536.0,12000.0,327680.0],"dense":[65536.0,42000.0,524288.0]},SIZE_BAND=[0.65,1.0,1.55];
const ZI={"IE":256.5,"DE":329.7,"SE-SE2":35.3,"SE-SE3":35.3,"FR":41.4,"GB":217.4,"FI":57.5,"NL":253.6,"BE":149.8,"ES":153.6,"PT":127.9,"IS":27.8,"NO":28.1,"CZ":401.5,"IT":284.8,"PL":588.6,"IL":492.7,"TH":545.74,"SG":497.1,"CN":525.3,"SA":692.0,"KR":417.1,"MY-WM":602.0,"ID":680.3,"JP":477.3,"IN":670.1,"TW":633.2,"AU-NSW":706.6,"AU-VIC":855.7,"AU-QLD":750.6,"AU-SA":295.6,"AU-WA":604.7,"AU-TAS":228.7,"AU-NT":746.1,"CA-QC":25.0,"CA-BC":44.9,"CA-ON":99.6,"CA-AB":439.0,"US-CAL-CISO":277.0,"US-MIDA-PJM":415.0,"US-TEX-ERCO":422.3,"US-MIDW-MISO":500.0,"US-SE-SOCO":486.6,"US-SW-AZPS":412.6,"US-NY-NYIS":301.2,"US-CAR-DUK":282.5,"US-TEN-TVA":363.5,"US-CENT-SWPP":469.4,"US-NE-ISNE":345.2,"US-NW-BPAT":56.0,"US-NW-AVA":354.0,"US-NW-NEVP":425.2,"US-NW-PACE":733.1,"US-NW-PACW":354.0};
const DIRECT_Z=new Set([]);
const CLOUD={"aws:us-east-1":"US-MIDA-PJM","aws:us-east-2":"US-MIDA-PJM","aws:us-west-2":"US-NW-PACW","aws:eu-west-1":"IE","aws:eu-north-1":"SE-SE3","azure:eastus":"US-MIDA-PJM","azure:eastus2":"US-MIDA-PJM","azure:westeurope":"NL","azure:swedencentral":"SE-SE3","gcp:us-central1":"US-CENT-SWPP","gcp:us-east5":"US-MIDA-PJM","gcp:europe-west1":"BE","gcp:europe-west4":"NL"};
const GR={"US":["US-MIDA-PJM","US-MIDW-MISO","US-TEX-ERCO","US-SE-SOCO","US-SW-AZPS","US-NW-BPAT","US-NW-PACW","US-NW-PACE","US-CENT-SWPP","US-CAL-CISO","US-TEN-TVA","US-NW-NEVP","US-NY-NYIS","US-NE-ISNE"],"EU":["DE","FR","NL","IE","SE-SE3","BE","FI"],"GLOBAL":["US-MIDA-PJM","US-MIDW-MISO","US-TEX-ERCO","US-SE-SOCO","US-SW-AZPS","US-NW-BPAT","US-NW-PACW","US-CENT-SWPP","US-CAL-CISO","US-TEN-TVA","GB","DE","FR","IE","NL","SE-SE3","FI","JP","SG","AU-NSW","IN","KR"]};
const GR_W={"US":{"US-MIDA-PJM":0.382,"US-MIDW-MISO":0.118,"US-TEX-ERCO":0.098,"US-SE-SOCO":0.08,"US-SW-AZPS":0.063,"US-NW-BPAT":0.059,"US-NW-PACW":0.041,"US-NW-PACE":0.039,"US-CENT-SWPP":0.037,"US-CAL-CISO":0.03,"US-TEN-TVA":0.03,"US-NW-NEVP":0.015,"US-NY-NYIS":0.005,"US-NE-ISNE":0.003},"EU":{"DE":0.37,"FR":0.2,"NL":0.14,"IE":0.14,"SE-SE3":0.06,"BE":0.05,"FI":0.04},"GLOBAL":{"US-MIDA-PJM":0.244,"US-MIDW-MISO":0.075,"US-TEX-ERCO":0.063,"US-SE-SOCO":0.051,"US-SW-AZPS":0.04,"US-NW-BPAT":0.038,"US-NW-PACW":0.026,"US-CENT-SWPP":0.024,"US-CAL-CISO":0.02,"US-TEN-TVA":0.019,"GB":0.05,"DE":0.058,"FR":0.031,"IE":0.022,"NL":0.022,"SE-SE3":0.01,"FI":0.007,"JP":0.055,"SG":0.042,"AU-NSW":0.038,"IN":0.035,"KR":0.03}};
const HW={
 h100:{"lbl":"NVIDIA H100","memGb":80,"tdp":700,"embQuality":2,"itRatio":1.599,"rackProfile":"air_node","gpuEmbKg":164,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.0,1.0,1.0],"dense":[1.0,1.0,1.0],"logo":["H100","nv"],"est":false},
 h800:{"lbl":"NVIDIA H800","memGb":80,"tdp":700,"embQuality":2,"itRatio":1.599,"rackProfile":"air_node","gpuEmbKg":164,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.95,1.0,1.15],"dense":[0.95,1.0,1.1],"logo":["H800","nv"],"est":false},
 h200:{"lbl":"NVIDIA H200","memGb":141,"tdp":700,"embQuality":3,"itRatio":1.599,"rackProfile":"air_node","gpuEmbKg":237,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.65,0.67,0.9],"dense":[0.8,0.85,0.95],"logo":["H200","nv"],"est":false},
 b200:{"lbl":"NVIDIA B200","memGb":180,"tdp":1000,"embQuality":2,"itRatio":1.524,"rackProfile":"air_node","gpuEmbKg":284,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.3,0.45,0.65],"dense":[0.45,0.62,0.75],"logo":["B200","nv"],"est":false},
 b300:{"lbl":"NVIDIA B300","memGb":288,"tdp":1200,"embQuality":3,"itRatio":1.495,"rackProfile":"air_node","gpuEmbKg":352,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.24,0.43,0.6],"dense":[0.4,0.56,0.7],"logo":["B300","nv"],"est":false},
 gb200:{"lbl":"NVIDIA GB200","memGb":188,"tdp":1200,"embQuality":3,"itRatio":1.376,"rackProfile":"liquid_orv3","gpuEmbKg":320,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.2,0.45,0.65],"dense":[0.35,0.55,0.7],"logo":["GB200","nv"],"est":false},
 gb300:{"lbl":"NVIDIA GB300","memGb":288,"tdp":1400,"embQuality":3,"itRatio":1.358,"rackProfile":"liquid_orv3","gpuEmbKg":385,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.18,0.4,0.6],"dense":[0.32,0.52,0.68],"logo":["GB300","nv"],"est":false},
 mi355x:{"lbl":"AMD MI355X","memGb":288,"tdp":1400,"embQuality":3,"itRatio":1.358,"rackProfile":"liquid_orv3","gpuEmbKg":352,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.45,0.6,0.85],"dense":[0.55,0.72,0.9],"logo":["MI355X","amd"],"est":false},
 mi300x:{"lbl":"AMD MI300X","memGb":192,"tdp":750,"embQuality":3,"itRatio":1.583,"rackProfile":"air_node","gpuEmbKg":277,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.9,1.2,1.5],"dense":[0.9,1.15,1.4],"logo":["MI300X","amd"],"est":false},
 mi325x:{"lbl":"AMD MI325X","memGb":256,"tdp":1000,"embQuality":3,"itRatio":1.524,"rackProfile":"air_node","gpuEmbKg":327,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.9,1.2,1.5],"dense":[0.9,1.15,1.4],"logo":["MI325X","amd"],"est":false},
 tpu_v4:{"lbl":"Google TPU v4","memGb":32,"tdp":170,"embQuality":2,"itRatio":1.43,"rackProfile":"tpu_pod","gpuEmbKg":693,"srvEmbKg":0,"lifeYr":6.0,"allIn":true,"fp4":false,"moe":[0.85,1.15,1.6],"dense":[0.8,1.05,1.45],"logo":["v4","tpu"],"est":false},
 tpu_v5e:{"lbl":"Google TPU v5e","memGb":16,"tdp":150,"embQuality":2,"itRatio":1.43,"rackProfile":"tpu_pod","gpuEmbKg":402,"srvEmbKg":0,"lifeYr":6.0,"allIn":true,"fp4":false,"moe":[0.65,0.9,1.3],"dense":[0.6,0.85,1.2],"logo":["v5e","tpu"],"est":false},
 tpu_v5p:{"lbl":"Google TPU v5p","memGb":95,"tdp":450,"embQuality":2,"itRatio":1.43,"rackProfile":"tpu_pod","gpuEmbKg":1101,"srvEmbKg":0,"lifeYr":6.0,"allIn":true,"fp4":false,"moe":[0.55,0.8,1.15],"dense":[0.55,0.78,1.1],"logo":["v5p","tpu"],"est":false},
 tpu_v6e:{"lbl":"Google TPU v6e","memGb":32,"tdp":250,"embQuality":2,"itRatio":1.43,"rackProfile":"tpu_pod","gpuEmbKg":692,"srvEmbKg":0,"lifeYr":6.0,"allIn":true,"fp4":false,"moe":[0.35,0.55,0.85],"dense":[0.4,0.58,0.85],"logo":["v6e","tpu"],"est":false},
 tpu_v7:{"lbl":"Google TPU v7 Ironwood","memGb":192,"tdp":800,"embQuality":3,"itRatio":1.43,"rackProfile":"tpu_pod","gpuEmbKg":1450,"srvEmbKg":0,"lifeYr":6.0,"allIn":true,"fp4":false,"moe":[0.22,0.35,0.65],"dense":[0.3,0.45,0.8],"logo":["v7","tpu"],"est":true},
 trainium2:{"lbl":"AWS Trainium2","memGb":96,"tdp":500,"embQuality":3,"itRatio":1.699,"rackProfile":"air_node","gpuEmbKg":200,"srvEmbKg":5700,"lifeYr":5.0,"allIn":false,"fp4":false,"moe":[0.6,0.95,1.4],"dense":[0.6,0.9,1.3],"logo":["Trn2","trn"],"est":true},
 trainium3:{"lbl":"AWS Trainium3","memGb":144,"tdp":900,"embQuality":3,"itRatio":1.418,"rackProfile":"liquid_orv3","gpuEmbKg":240,"srvEmbKg":5700,"lifeYr":5.0,"allIn":false,"fp4":true,"moe":[0.2,0.38,0.65],"dense":[0.3,0.5,0.8],"logo":["Trn3","trn"],"est":true},
 ascend_910c:{"lbl":"Huawei Ascend 910C","memGb":128,"tdp":600,"embQuality":3,"itRatio":1.502,"rackProfile":"liquid_orv3","gpuEmbKg":315,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.6,1.2,2.5],"dense":[0.7,1.3,2.5],"logo":["910C","asc"],"est":true},
 vr200:{"lbl":"NVIDIA Vera Rubin (est.)","memGb":288,"tdp":2300,"embQuality":3,"itRatio":1.316,"rackProfile":"liquid_orv3","gpuEmbKg":420,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.12,0.25,0.45],"dense":[0.15,0.3,0.55],"logo":["VR200","nv"],"est":true,"opt":true},
 h20:{"lbl":"NVIDIA H20 (est.)","memGb":96,"tdp":400,"embQuality":3,"itRatio":1.786,"rackProfile":"air_node","gpuEmbKg":180,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.6,1.0,2.0],"dense":[0.7,1.2,2.5],"logo":["H20","nv"],"est":true,"opt":true},
 maia200:{"lbl":"Microsoft Maia 200 (est.)","memGb":216,"tdp":750,"embQuality":3,"itRatio":1.452,"rackProfile":"liquid_orv3","gpuEmbKg":295,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.35,0.55,0.9],"dense":[0.4,0.6,0.95],"logo":["M200","maia"],"est":true,"opt":true},
 ascend_950pr:{"lbl":"Huawei Ascend 950PR (est.)","memGb":112,"tdp":600,"embQuality":3,"itRatio":1.641,"rackProfile":"air_node","gpuEmbKg":300,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[1.1,2.1,4.2],"dense":[1.1,2.1,4.2],"logo":["950PR","asc"],"est":true,"opt":true},
 zhenwu_810e:{"lbl":"Alibaba Zhenwu 810E (est.)","memGb":96,"tdp":400,"embQuality":3,"itRatio":1.786,"rackProfile":"air_node","gpuEmbKg":180,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.7,1.5,3.0],"dense":[0.7,1.8,3.7],"logo":["810E","zw"],"est":true,"opt":true},
 rtx6000pro:{"lbl":"NVIDIA RTX PRO 6000 (est.)","memGb":96,"tdp":600,"embQuality":3,"itRatio":1.641,"rackProfile":"air_node","gpuEmbKg":162,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.5,0.75,1.9],"dense":[0.75,1.05,2.1],"logo":["PRO6K","nv"],"est":true,"opt":true},
 h100_nvl:{"lbl":"NVIDIA H100 NVL (est.)","memGb":94,"tdp":400,"embQuality":3,"itRatio":1.786,"rackProfile":"air_node","gpuEmbKg":175,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.7,0.8,1.1],"dense":[0.7,0.8,1.0],"logo":["NVL","nv"],"est":true,"opt":true},
 a100:{"lbl":"NVIDIA A100 (est.)","memGb":80,"tdp":400,"embQuality":3,"itRatio":1.786,"rackProfile":"air_node","gpuEmbKg":155,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.0,1.45,2.9],"dense":[0.95,1.1,2.0],"logo":["A100","nv"],"est":true,"opt":true},
 h100_pcie:{"lbl":"NVIDIA H100 PCIe (80 GB)","memGb":80,"tdp":350,"embQuality":3,"itRatio":1.848,"rackProfile":"air_node","gpuEmbKg":164,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.95,1.25,1.65],"dense":[0.9,1.15,1.5],"logo":["H100_P","nv"],"est":true,"opt":true},
 h200_nvl:{"lbl":"NVIDIA H200 NVL (141 GB)","memGb":141,"tdp":600,"embQuality":3,"itRatio":1.641,"rackProfile":"air_node","gpuEmbKg":237,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.65,0.75,1.05],"dense":[0.75,0.88,1.1],"logo":["H200_N","nv"],"est":true,"opt":true},
 l40s:{"lbl":"NVIDIA L40S (48 GB)","memGb":48,"tdp":350,"embQuality":3,"itRatio":1.848,"rackProfile":"air_node","gpuEmbKg":105,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.3,1.75,2.4],"dense":[1.2,1.6,2.15],"logo":["L40S","nv"],"est":true,"opt":true},
 l4:{"lbl":"NVIDIA L4 (24 GB)","memGb":24,"tdp":72,"embQuality":3,"itRatio":3.772,"rackProfile":"air_node","gpuEmbKg":55,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.4,2.1,3.2],"dense":[1.2,1.75,2.6],"logo":["L4","nv"],"est":true,"opt":true},
 mi350x:{"lbl":"AMD Instinct MI350X (288 GB)","memGb":288,"tdp":1000,"embQuality":3,"itRatio":1.524,"rackProfile":"air_node","gpuEmbKg":352,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.48,0.65,0.92],"dense":[0.58,0.76,0.96],"logo":["MI350X","nv"],"est":true,"opt":true},
 gaudi3:{"lbl":"Intel Gaudi 3 (128 GB)","memGb":128,"tdp":600,"embQuality":3,"itRatio":1.641,"rackProfile":"air_node","gpuEmbKg":227,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.85,1.15,1.65],"dense":[0.85,1.1,1.55],"logo":["GAUDI3","nv"],"est":true,"opt":true},
 gaudi2:{"lbl":"Intel Gaudi 2 (96 GB)","memGb":96,"tdp":600,"embQuality":3,"itRatio":1.641,"rackProfile":"air_node","gpuEmbKg":182,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.25,1.65,2.3],"dense":[1.15,1.5,2.0],"logo":["GAUDI2","nv"],"est":true,"opt":true},
 ascend_910b:{"lbl":"Huawei Ascend 910B (64 GB)","memGb":64,"tdp":400,"embQuality":3,"itRatio":1.786,"rackProfile":"air_node","gpuEmbKg":170,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.2,1.8,2.8],"dense":[1.15,1.7,2.6],"logo":["ASCEND","nv"],"est":true,"opt":true},
 ascend_950dt:{"lbl":"Huawei Ascend 950DT (144 GB)","memGb":144,"tdp":600,"embQuality":3,"itRatio":1.502,"rackProfile":"liquid_orv3","gpuEmbKg":265,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.45,0.85,1.6],"dense":[0.55,0.95,1.7],"logo":["ASCEND","nv"],"est":true,"opt":true},
 kunlun_p800:{"lbl":"Baidu Kunlunxin P800 (96 GB)","memGb":96,"tdp":350,"embQuality":3,"itRatio":1.848,"rackProfile":"air_node","gpuEmbKg":190,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.9,1.45,2.4],"dense":[0.9,1.4,2.3],"logo":["KUNLUN","nv"],"est":true,"opt":true},
 cambricon_mlu590:{"lbl":"Cambricon Siyuan MLU590 (64 GB)","memGb":64,"tdp":330,"embQuality":3,"itRatio":1.879,"rackProfile":"air_node","gpuEmbKg":165,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.2,1.85,2.9],"dense":[1.15,1.75,2.7],"logo":["CAMBRI","nv"],"est":true,"opt":true},
 zhenwu_m890:{"lbl":"Alibaba T-Head Zhenwu M890 (144 GB)","memGb":144,"tdp":400,"embQuality":3,"itRatio":1.786,"rackProfile":"air_node","gpuEmbKg":230,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.8,1.4,2.5],"dense":[0.85,1.45,2.5],"logo":["ZHENWU","nv"],"est":true,"opt":true},
 inferentia2:{"lbl":"AWS Inferentia2 (32 GB)","memGb":32,"tdp":175,"embQuality":3,"itRatio":2.347,"rackProfile":"air_node","gpuEmbKg":100,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.85,1.25,1.9],"dense":[0.8,1.15,1.75],"logo":["INFERE","nv"],"est":true,"opt":true},
 furiosa_rngd:{"lbl":"FuriosaAI RNGD (48 GB)","memGb":48,"tdp":180,"embQuality":3,"itRatio":2.319,"rackProfile":"air_node","gpuEmbKg":118,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.55,0.9,1.5],"dense":[0.5,0.85,1.4],"logo":["FURIOS","nv"],"est":true,"opt":true},
 qualcomm_ai100_ultra:{"lbl":"Qualcomm Cloud AI 100 Ultra (128 GB)","memGb":128,"tdp":150,"embQuality":3,"itRatio":2.513,"rackProfile":"air_node","gpuEmbKg":95,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[1.1,1.7,2.8],"dense":[1.0,1.55,2.5],"logo":["QUALCO","nv"],"est":true,"opt":true},
 mi455x:{"lbl":"AMD Instinct MI455X Helios (432 GB)","memGb":432,"tdp":2300,"embQuality":3,"itRatio":1.316,"rackProfile":"liquid_orv3","gpuEmbKg":510,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.15,0.3,0.55],"dense":[0.2,0.35,0.6],"logo":["MI455X","nv"],"est":true,"opt":true},
 maia300:{"lbl":"Microsoft Maia 300 (288 GB)","memGb":288,"tdp":950,"embQuality":3,"itRatio":1.409,"rackProfile":"liquid_orv3","gpuEmbKg":385,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.15,0.3,0.55],"dense":[0.2,0.35,0.6],"logo":["MAIA30","nv"],"est":true,"opt":true},
 mtia300:{"lbl":"Meta MTIA 300 (216 GB)","memGb":216,"tdp":800,"embQuality":3,"itRatio":1.439,"rackProfile":"liquid_orv3","gpuEmbKg":295,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.4,0.65,1.05],"dense":[0.45,0.7,1.1],"logo":["MTIA30","nv"],"est":true,"opt":true},
 mtia400:{"lbl":"Meta MTIA 400 (288 GB)","memGb":288,"tdp":1200,"embQuality":3,"itRatio":1.376,"rackProfile":"liquid_orv3","gpuEmbKg":355,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.28,0.48,0.85],"dense":[0.35,0.55,0.9],"logo":["MTIA40","nv"],"est":true,"opt":true},
 jalapeno:{"lbl":"OpenAI-Broadcom Jalapeno (216 GB)","memGb":216,"tdp":700,"embQuality":3,"itRatio":1.466,"rackProfile":"liquid_orv3","gpuEmbKg":310,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":true,"moe":[0.14,0.28,0.55],"dense":[0.18,0.34,0.6],"logo":["JALAPE","nv"],"est":true,"opt":true},
 qualcomm_ai200:{"lbl":"Qualcomm Dragonfly AI200 (768 GB)","memGb":768,"tdp":2000,"embQuality":3,"itRatio":1.326,"rackProfile":"liquid_orv3","gpuEmbKg":260,"srvEmbKg":5700,"lifeYr":null,"allIn":false,"fp4":false,"moe":[0.35,0.7,1.35],"dense":[0.4,0.75,1.4],"logo":["QUALCO","nv"],"est":true,"opt":true}
};
const NON_GPU_LOGO={"groq":["LPU","lpu"],"cerebras":["WSE-3","wse"],"sambanova":["RDU","rdu"],"tenstorrent":["TT","tt"]};
const NON_GPU_BANDS={"groq":[0.8,2.5,10.0],"cerebras":[0.9,2.5,8.0],"sambanova":[0.6,1.4,5.0],"tenstorrent":[1.2,2.0,3.8]},NON_GPU_EMB={"groq":[600,1800,5000],"cerebras":[800,2400,6000],"sambanova":[500,1100,2500],"tenstorrent":[450,950,2000]},PROV_LIFE={"amazon bedrock":5.0,"claude platform on aws":5.0,"coreweave":6.0,"google":6.0,"google ai studio":6.0};
// [name, id, totalB, activeB, nativeBits, arch, Lstar, kvBytesPerTok, routing, kvLocal=[bytesPerTok,window]|null]
const MODELS=[
 ["Llama 3.1 8B","meta-llama/llama-3.1-8b-instruct",8,8,16,"dense",61000,131072,null,null],
 ["Qwen3 14B","qwen/qwen3-14b",14.8,14.8,16,"dense",35000,163840,null,null],
 ["Mistral Small 3.1","mistralai/mistral-small-3.1-24b-instruct",24,24,16,"dense",35000,163840,null,null],
 ["Gemma 3 27B","google/gemma-3-27b-it",27.4,27.4,16,"dense",669000,81920,null,[425984,1024]],
 ["Gemma 4 26B A4B","google/gemma-4-26b-a4b-it",25.2,3.8,16,"gqa_moe",93000,20480,[128,8,2.0,2.0],[204800,1024]],
 ["Gemma 4 31B","google/gemma-4-31b-it",30.7,30.7,16,"dense",187000,81920,null,[819200,1024]],
 ["Qwen3 32B","qwen/qwen3-32b",32.8,32.8,16,"dense",35000,262144,null,null],
 ["Llama 3.3 70B","meta-llama/llama-3.3-70b-instruct",70,70,16,"dense",108000,327680,null,null],
 ["Llama 3.1 405B","meta-llama/llama-3.1-405b-instruct",405,405,16,"dense",120000,516096,null,null],
 ["Llama 4 Maverick","meta-llama/llama-4-maverick",400,17,16,"gqa_moe",45000,49152,[128,1,1.0,2.0],null],
 ["Qwen3 235B A22B","qwen/qwen3-235b-a22b",235,22,16,"gqa_moe",45000,192512,[128,8,2.0,2.0],null],
 ["Qwen3.5 397B A17B","qwen/qwen3.5-397b-a17b",397,17,8,"hybrid_moe",138000,30720,[512,10,1.0,2.0],null],
 ["DeepSeek V3 / R1","deepseek/deepseek-r1",671,37,8,"mla_moe",30000,70272,[256,8,1.0,2.0],null],
 ["Kimi K2.5","moonshotai/kimi-k2.5",1000,32,4,"mla_moe",30000,70272,[384,8,0.53,2.0],null],
 ["GLM-5","z-ai/glm-5",744,40,8,"mla_moe",30000,89856,[256,8,1.0,2.0],null],
 ["MiniMax M2.5","minimax/minimax-m2.5",230,10,8,"gqa_moe",45000,253952,[256,8,1.0,2.0],null],
 ["gpt-oss-120b","openai/gpt-oss-120b",117,5.1,4,"hybrid_moe",69000,36864,[128,4,0.53,2.0],[36864,128]],
 ["Qwen3 Coder 30B A3B","qwen/qwen3-coder-30b-a3b-instruct",30.5,3.3,16,"gqa_moe",45000,98304,[128,8,2.0,2.0],null],
 ["Qwen3 Coder 480B A35B","qwen/qwen3-coder",480,35,16,"gqa_moe",45000,253952,[160,8,2.0,2.0],null]
];
// USD per 1M tokens [prompt, completion]: OpenRouter list prices as of 2026-12-25 (data/list_prices.json), or indicative where MODEL_PRICE_BASIS says so
const MODEL_PRICES={"meta-llama/llama-3.1-8b-instruct":[0.02,0.04],"qwen/qwen3-14b":[0.12,0.24],"mistralai/mistral-small-3.1-24b-instruct":[0.351,0.555],"google/gemma-3-27b-it":[0.08,0.16],"google/gemma-4-26b-a4b-it":[0.075,0.225],"google/gemma-4-31b-it":[0.069,0.115],"qwen/qwen3-32b":[0.08,0.28],"meta-llama/llama-3.3-70b-instruct":[0.59,0.79],"meta-llama/llama-3.1-405b-instruct":[0.8,1.0],"meta-llama/llama-4-maverick":[0.35,1.0],"qwen/qwen3-235b-a22b":[0.14,0.8],"qwen/qwen3.5-397b-a17b":[0.45,3.0],"deepseek/deepseek-r1":[0.5,2.15],"moonshotai/kimi-k2.5":[0.6,3.0],"z-ai/glm-5":[0.6,1.92],"minimax/minimax-m2.5":[0.3,1.2],"openai/gpt-oss-120b":[0.09,0.36],"qwen/qwen3-coder-30b-a3b-instruct":[0.15,0.6],"qwen/qwen3-coder":[0.3,1.0]};
const MODEL_CACHE_READ={"meta-llama/llama-3.1-8b-instruct":0.02,"qwen/qwen3-14b":0.12,"mistralai/mistral-small-3.1-24b-instruct":0.351,"google/gemma-3-27b-it":0.08,"google/gemma-4-26b-a4b-it":0.0375,"google/gemma-4-31b-it":0.034,"qwen/qwen3-32b":0.08,"meta-llama/llama-3.3-70b-instruct":0.295,"meta-llama/llama-4-maverick":0.17,"qwen/qwen3-235b-a22b":0.05,"qwen/qwen3.5-397b-a17b":0.22,"deepseek/deepseek-r1":0.35,"moonshotai/kimi-k2.5":0.1,"z-ai/glm-5":0.12,"minimax/minimax-m2.5":0.06,"openai/gpt-oss-120b":0.09,"qwen/qwen3-coder-30b-a3b-instruct":0.15,"qwen/qwen3-coder":0.1};
const MODEL_PRICE_BASIS={"meta-llama/llama-3.1-8b-instruct":"list","qwen/qwen3-14b":"list","mistralai/mistral-small-3.1-24b-instruct":"list","google/gemma-3-27b-it":"list","google/gemma-4-26b-a4b-it":"list","google/gemma-4-31b-it":"list","qwen/qwen3-32b":"list","meta-llama/llama-3.3-70b-instruct":"list","meta-llama/llama-3.1-405b-instruct":"indicative","meta-llama/llama-4-maverick":"list","qwen/qwen3-235b-a22b":"list","qwen/qwen3.5-397b-a17b":"list","deepseek/deepseek-r1":"list","moonshotai/kimi-k2.5":"list","z-ai/glm-5":"list","minimax/minimax-m2.5":"list","openai/gpt-oss-120b":"list","qwen/qwen3-coder-30b-a3b-instruct":"list","qwen/qwen3-coder":"list"};
const MODEL_CAVEATS={"qwen/qwen3-coder":"Qwen3 Coder 480B estimates may be low. The model does not explicitly account for communication between GPUs.","qwen/qwen3-coder-480b-a35b-instruct-fp8":"Qwen3 Coder 480B estimates may be low. The model does not explicitly account for communication between GPUs."};
const POWER_SHARE={"qwen/qwen3-30b-a3b":{"64":1.112},"qwen/qwen3-coder-30b-a3b-instruct":{"64":1.112},"mistralai/mixtral-8x7b-instruct":{"64":1.219,"8":1.011},"google/gemma-4-26b-a4b-it":{"64":1.062}};  // models and batch sizes that imply more power than the GPUs allow
const PRICES_AS_OF="2026-12-25";
// Single-GPU InferenceX rows [gpu, precBits, scenario, basis, p25, p50, p75, nPoints, at64]
const IX_ROWS={"deepseek/deepseek-r1":[["b200",4,"1k/1k","gpu",0.9453,2.2264,4.7203,18,0.9906],["mi355x",4,"1k/1k","gpu",2.0947,3.226,5.4782,10,1.5875],["mi355x",8,"1k/1k","gpu",2.4521,3.8549,6.7773,13,2.1264],["b200",4,"8k/1k","gpu",1.4788,2.9515,4.9098,18,1.541],["mi355x",4,"8k/1k","gpu",3.1377,4.162,7.4314,30,2.8354],["h200",8,"8k/1k","gpu",3.8128,5.2639,7.029,22,3.4104],["mi300x",8,"8k/1k","gpu",9.0598,11.0894,14.6489,5,7.7352],["mi325x",8,"8k/1k","gpu",9.1847,11.3879,14.4674,10,8.3195],["mi355x",8,"8k/1k","gpu",3.9888,5.4181,8.3712,18,3.5716]],"moonshotai/kimi-k2.5":[["b200",4,"1k/1k","gpu",2.1367,5.0087,9.4046,11,1.3155],["b300",4,"1k/1k","gpu",1.4146,3.1768,7.3142,11,1.1296],["mi355x",4,"1k/1k","gpu",2.1426,3.1364,4.5414,16,1.6015],["b200",4,"8k/1k","gpu",2.0447,3.1886,7.4443,42,2.3683],["b300",4,"8k/1k","gpu",1.3033,2.2876,5.0168,25,1.7708],["mi355x",4,"8k/1k","gpu",2.546,3.1906,4.5622,18,2.1344]],"qwen/qwen3.5-397b-a17b":[["b200",4,"1k/1k","gpu",0.4028,0.7814,1.5793,30,0.6232],["b300",4,"1k/1k","gpu",0.469,0.7578,1.2336,24,0.4577],["mi355x",4,"1k/1k","gpu",0.7028,1.2904,1.8687,19,0.6386],["b200",8,"1k/1k","gpu",0.6716,1.3501,2.6714,16,0.7772],["h100",8,"1k/1k","gpu",1.529,2.6524,3.8868,13,1.2513],["h200",8,"1k/1k","gpu",1.3971,1.8379,2.7806,11,1.2083],["mi355x",8,"1k/1k","gpu",0.7929,1.3259,2.292,14,0.9693],["b200",16,"1k/1k","gpu",1.8581,3.0215,4.5059,10,1.4087],["b200",4,"8k/1k","gpu",0.6354,0.9705,1.7818,27,0.5756],["b300",4,"8k/1k","gpu",0.7138,0.9278,1.342,24,0.6927],["gb300",4,"8k/1k","gpu",0.4886,1.0351,2.0523,10,0.8948],["mi355x",4,"8k/1k","gpu",0.939,1.5384,2.0767,19,0.8558],["rtx6000pro",4,"8k/1k","gpu",1.8104,2.6764,4.851,16,1.4855],["b200",8,"8k/1k","gpu",0.8004,1.3827,2.6284,24,1.0911],["b300",8,"8k/1k","gpu",1.0056,1.3696,1.8224,14,1.1286],["gb200",8,"8k/1k","gpu",0.749,1.6168,3.119,21,1.364],["gb300",8,"8k/1k","gpu",1.3018,2.2258,4.2852,9,1.3018],["h100",8,"8k/1k","gpu",2.1183,3.063,4.2998,13,2.1183],["h200",8,"8k/1k","gpu",2.1072,2.5954,3.5282,11,1.9169],["mi325x",8,"8k/1k","gpu",5.5312,8.0989,12.1556,5,4.4756],["mi355x",8,"8k/1k","gpu",1.3685,1.9722,2.8893,35,1.5414],["b200",16,"8k/1k","gpu",2.4804,3.4021,4.7351,10,2.0676]],"z-ai/glm-5":[["b200",4,"1k/1k","gpu",1.1003,2.2116,4.5445,16,1.2776],["mi355x",4,"1k/1k","gpu",1.6313,3.3105,5.1682,10,1.4847],["b200",8,"1k/1k","gpu",2.1259,3.9633,6.0091,13,2.4328],["b200",4,"8k/1k","gpu",2.2726,3.3752,5.6299,16,2.4616],["mi355x",4,"8k/1k","gpu",2.9148,4.8618,6.9125,10,2.7844],["b200",8,"8k/1k","gpu",4.2264,6.1159,9.1842,15,4.5989],["mi355x",8,"8k/1k","gpu",7.4181,7.7077,12.3655,7,7.7077]],"openai/gpt-oss-120b":[["b200",4,"1k/1k","gpu",0.2264,0.3907,0.6985,19,0.1852],["h200",4,"1k/1k","gpu",0.4301,0.7508,0.9038,16,0.3171],["mi325x",4,"1k/1k","gpu",1.1416,1.7668,2.7741,20,0.7248],["mi355x",4,"1k/1k","gpu",0.2973,0.7977,1.2705,11,0.1723],["b200",4,"8k/1k","gpu",0.3227,0.4744,0.7091,18,0.2881],["h200",4,"8k/1k","gpu",0.7489,0.8943,1.1861,19,0.5494],["mi325x",4,"8k/1k","gpu",1.8633,3.0609,4.0395,12,0.7741],["mi355x",4,"8k/1k","gpu",0.3633,0.6341,1.7002,9,0.2922]],"minimax/minimax-m2.5":[["b200",4,"1k/1k","gpu",0.2038,0.703,1.4633,26,0.4596],["b300",4,"1k/1k","gpu",0.1221,0.3104,1.1975,24,0.4062],["mi355x",4,"1k/1k","gpu",0.7101,1.0285,1.5716,14,0.5739],["b200",8,"1k/1k","gpu",0.3069,0.6748,1.4305,9,0.6748],["h100",8,"1k/1k","gpu",1.2483,1.8372,2.7326,6,1.1225],["h200",8,"1k/1k","gpu",0.7532,2.1014,3.46,9,0.7532],["mi325x",8,"1k/1k","gpu",1.0212,1.8128,3.166,13,1.2353],["mi355x",8,"1k/1k","gpu",0.5558,1.1761,2.623,17,0.7449],["b200",4,"8k/1k","gpu",0.5038,0.8453,1.565,21,0.6103],["b300",4,"8k/1k","gpu",0.4847,0.8227,1.4973,20,0.54],["mi355x",4,"8k/1k","gpu",1.1757,1.5053,2.0274,14,1.1042],["b200",8,"8k/1k","gpu",0.8601,1.149,1.8571,16,1.0277],["h100",8,"8k/1k","gpu",2.1165,2.7377,3.6886,6,1.9965],["h200",8,"8k/1k","gpu",1.3062,1.9387,3.3671,9,1.3062],["mi325x",8,"8k/1k","gpu",2.5271,3.1908,4.6399,12,2.5135],["mi355x",8,"8k/1k","gpu",1.3583,2.5287,4.767,24,1.4215]],"meta-llama/llama-3.3-70b-instruct":[]};
const IX_ALIASES={"deepseek/deepseek-r1-0528":"deepseek/deepseek-r1","deepseek/deepseek-chat":"deepseek/deepseek-r1","deepseek/deepseek-chat-v3":"deepseek/deepseek-r1","deepseek/deepseek-chat-v3-0324":"deepseek/deepseek-r1","deepseek/deepseek-v3.1":"deepseek/deepseek-r1","meta-llama/llama-3.1-70b-instruct":"meta-llama/llama-3.3-70b-instruct"};
const IX_SHOW=[["openai/gpt-oss-120b","b200",4],["openai/gpt-oss-120b","h200",4],["deepseek/deepseek-r1","b200",4],["deepseek/deepseek-r1","h200",8],["moonshotai/kimi-k2.5","b200",4],["z-ai/glm-5","b200",8],["qwen/qwen3.5-397b-a17b","b200",8],["minimax/minimax-m2.5","h100",8]];
const P=d=>d.flatMap(z=>z[0]=="@"?GR[z.slice(1)]:[z]);
const BTM_XAI={zones:new Set(["US-TEN-TVA"]),f:[0.1,0.6],efDir:[450,500,600],efLife:[490,560,700]};
const BTM_OAI={zones:new Set(["US-TEX-ERCO"]),f:[0.0,0.5],efDir:[450,500,600],efLife:[490,560,700]};
// [name, tag, conf, pueBand, pueSrc, zones, hwLargeMoe, hwDense, chip, btm, serves, zw, provider, disclosure, quality]
// serves: {m: model slugs offered pay-per-token, n: {slug: note}, d: as-of date} or null if unchecked
const LABEL_INFO={"pue_categories":{},"spec_version":"1.1.0","estimator_version":"0.14.0","grid_vintage":"2026-12-07","disclosure_as_of":"2027-01-01"};
const METER_BOUNDARIES={"server_ac":"point_d_pue3","server_rate":"point_d_pue3_modeled","server_forecast":"point_d_pue3_modeled","tier1_empirical_exact":"point_d_pue3_modeled","tier2_empirical_scaled":"point_d_pue3_modeled","tier3_arch_interpolated":"nvml_to_point_d","tier3_moe_routing_physics":"nvml_to_point_d","tier3_moe_routing_large_ep":"nvml_to_point_d","tier4_parametric_hw":"parametric_point_d","tier5_parametric_h100_fallback":"parametric_point_d"};
const RACK_ARCH={"air_node":"dgx_h100_air","liquid_orv3":"gb200_nvl72_liquid","tpu_pod":"google_tpu_pod"};
const DISCLOSURE_TIERS=["S","A","B","C","D","F"];
const DQ_SIZE={"published":1,"user_override":2,"user_estimated":4};
const DQ_ENERGY={"1":2,"2":2,"3":3,"4":3,"5":4},DQ_HW_OVERRIDE={"provider_model_override":2,"user":2,"gemini_tpu_assumption":4};
const MODEL_HW={"Together":{"deepseek/deepseek-chat":{"gb200":1.0},"deepseek/deepseek-chat-v3":{"gb200":1.0},"deepseek/deepseek-chat-v3-0324":{"gb200":1.0},"deepseek/deepseek-v3.1":{"gb200":1.0},"deepseek/deepseek-r1":{"gb200":1.0},"deepseek/deepseek-r1-0528":{"gb200":1.0}},"Fireworks":{"moonshotai/kimi-k2":{"b200":1.0},"moonshotai/kimi-k2.5":{"b200":1.0},"meta-llama/llama-3.1-405b-instruct":{"mi300x":1.0}}};
const PUE_ALTERNATIVES={"Claude Platform on AWS":[1.08,1.14,1.22]},ANNUAL_SPAN=["Claude Platform on AWS","InferenceNet","ModelRun","Modular","Morph","Pareto Inference","Relace","Wafer","Sail Research"],NO_GRID_DATA=["InferenceNet"];
const PROV=[
 ["Amazon Bedrock · eu-north-1 (Stockholm)","amazon-bedrock/eu-north-1","official",[1.07,1.09,1.12],"published_region",["aws:eu-north-1"],{"trainium2":0.55,"trainium3":0.15,"b200":0.15,"h200":0.15},{"trainium2":0.55,"trainium3":0.15,"h100":0.15,"h200":0.15},null,null,{"m":["qwen/qwen3-32b","qwen/qwen3-235b-a22b","deepseek/deepseek-r1","moonshotai/kimi-k2.5","z-ai/glm-5","minimax/minimax-m2.5","openai/gpt-oss-120b"],"n":{"deepseek/deepseek-r1":"served as DeepSeek V3.2 (same 671B/37B size)","qwen/qwen3-235b-a22b":"Qwen3 235B A22B 2507"},"d":"2026-12-10"},null,"Amazon Bedrock",{"tier":"A","pts":19,"max":39,"pct":48.7},{"energy":4,"grid":3,"location":3,"PUE":1,"hardware":3,"model_size":1,"embodied":4}],
 ["Nebius · Finland","nebius/eu-north1","official",[1.18,1.2,1.23],"published_region",["FI"],{"b200":1.0},{"h200":1.0},null,null,null,null,"Nebius",{"tier":"C","pts":11,"max":39,"pct":28.2},{"energy":4,"grid":3,"location":3,"PUE":1,"hardware":3,"model_size":1,"embodied":4}],
 ["Mistral · eu (FR)","mistral/eu","reported",[1.15,1.25,1.4],"class:neocloud_colo",["@EU"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["EU"],"Mistral",{"tier":"A","pts":24,"max":54,"pct":44.4},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":4,"model_size":1,"embodied":4}],
 ["Amazon Bedrock · eu-west-1","amazon-bedrock/eu-west-1","official",[1.09,1.11,1.14],"published_region",["aws:eu-west-1"],{"trainium2":0.55,"trainium3":0.15,"b200":0.15,"h200":0.15},{"trainium2":0.55,"trainium3":0.15,"h100":0.15,"h200":0.15},null,null,{"m":["google/gemma-3-27b-it","qwen/qwen3-32b","minimax/minimax-m2.5","openai/gpt-oss-120b"],"n":{"google/gemma-3-27b-it":"listed as the pretrained (PT) checkpoint"},"d":"2026-12-10"},null,"Amazon Bedrock",{"tier":"A","pts":19,"max":39,"pct":48.7},{"energy":4,"grid":3,"location":3,"PUE":1,"hardware":3,"model_size":1,"embodied":4}],
 ["Google Vertex · europe-west4","google-vertex/europe-west4","official",[1.05,1.07,1.09],"published_region",["gcp:europe-west4"],{"h200":0.5,"b200":0.5},{"h100":0.6,"h200":0.4},null,null,{"m":["mistralai/mistral-small-3.1-24b-instruct"],"n":{"mistralai/mistral-small-3.1-24b-instruct":"partner model"},"d":"2026-12-10"},null,"Google",{"tier":"B","pts":12,"max":39,"pct":30.8},{"energy":4,"grid":3,"location":3,"PUE":1,"hardware":3,"model_size":1,"embodied":4}],
 ["Google Vertex · us","google-vertex/us","official",[1.07,1.1,1.13],"published_region",["gcp:us-central1","gcp:us-east5"],{"h200":0.5,"b200":0.5},{"h100":0.6,"h200":0.4},null,null,{"m":["mistralai/mistral-small-3.1-24b-instruct","meta-llama/llama-4-maverick","openai/gpt-oss-120b"],"n":{"mistralai/mistral-small-3.1-24b-instruct":"partner model, us-central1 only","meta-llama/llama-4-maverick":"us-east5 only","openai/gpt-oss-120b":"global endpoint, processed in the US","meta-llama/llama-3.3-70b-instruct":"retired 21 October 2026","qwen/qwen3-235b-a22b":"retired 21 October 2026","deepseek/deepseek-r1":"retired 21 October 2026","z-ai/glm-5":"retired 21 October 2026"},"d":"2026-12-10"},null,"Google",{"tier":"B","pts":12,"max":39,"pct":30.8},{"energy":4,"grid":3,"location":3,"PUE":1,"hardware":3,"model_size":1,"embodied":4}],
 ["Google AI Studio (TPU)","google-ai-studio/global","unknown",[1.06,1.09,1.14],"published",["@GLOBAL"],{"tpu_v7":0.5,"tpu_v6e":0.5},{"tpu_v6e":0.7,"tpu_v5e":0.3},null,null,{"m":["google/gemma-4-31b-it","google/gemma-4-26b-a4b-it"],"n":{"google/gemma-4-31b-it":"free tier only; no paid price","google/gemma-4-26b-a4b-it":"free tier only; no paid price","google/gemma-3-27b-it":"no longer listed; the Gemini API hosts Gemma 4 only"},"d":"2026-12-11"},GR_W["GLOBAL"],"Google AI Studio",{"tier":"C","pts":18.2,"max":54,"pct":33.7},{"energy":4,"grid":5,"location":5,"PUE":2,"hardware":3,"model_size":1,"embodied":4}],
 ["Amazon Bedrock · us","amazon-bedrock/us","official",[1.08,1.1333,1.18],"published_region",["aws:us-east-1","aws:us-east-2","aws:us-west-2"],{"trainium2":0.55,"trainium3":0.15,"b200":0.15,"h200":0.15},{"trainium2":0.55,"trainium3":0.15,"h100":0.15,"h200":0.15},null,null,{"m":["meta-llama/llama-3.1-8b-instruct","google/gemma-3-27b-it","qwen/qwen3-32b","meta-llama/llama-3.3-70b-instruct","meta-llama/llama-4-maverick","qwen/qwen3-235b-a22b","deepseek/deepseek-r1","moonshotai/kimi-k2.5","z-ai/glm-5","minimax/minimax-m2.5","openai/gpt-oss-120b"],"n":{"google/gemma-3-27b-it":"listed as the pretrained (PT) checkpoint","qwen/qwen3-235b-a22b":"Qwen3 235B A22B 2507, us-east-2 and us-west-2 only","meta-llama/llama-3.1-405b-instruct":"legacy, end of life 7 July 2026","mistralai/mistral-small-3.1-24b-instruct":"Bedrock's Mistral Small is the 2024 model"},"d":"2026-12-10"},null,"Amazon Bedrock",{"tier":"A","pts":19,"max":39,"pct":48.7},{"energy":4,"grid":3,"location":3,"PUE":1,"hardware":3,"model_size":1,"embodied":4}],
 ["Azure · Global Standard","azure/global","unknown",[1.12,1.17,1.24],"published",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.6,"h200":0.4},null,null,{"m":["mistralai/mistral-small-3.1-24b-instruct","meta-llama/llama-3.3-70b-instruct","meta-llama/llama-4-maverick","deepseek/deepseek-r1","moonshotai/kimi-k2.5"],"n":{"mistralai/mistral-small-3.1-24b-instruct":"partner model mistral-small-2503","deepseek/deepseek-r1":"served as DeepSeek V3.2 (same 671B/37B size)","moonshotai/kimi-k2.5":"preview"},"d":"2026-12-10"},GR_W["GLOBAL"],"Azure",{"tier":"A","pts":18,"max":39,"pct":46.2},{"energy":4,"grid":5,"location":5,"PUE":2,"hardware":3,"model_size":1,"embodied":4}],
 ["Crusoe","crusoe","official",[1.1,1.204,1.4],"facility_scoped",["US-TEX-ERCO","US-MIDA-PJM","US-NW-NEVP","IS","NO"],{"b200":1.0},{"h200":1.0},null,null,null,null,"Crusoe",{"tier":"A","pts":16,"max":39,"pct":41.0},{"energy":4,"grid":3,"location":3,"PUE":2,"hardware":3,"model_size":1,"embodied":4}],
 ["CoreWeave","coreweave","official",[1.1,1.18,1.3],"class:ai_factory",["US-NY-NYIS","US-MIDA-PJM","US-SE-SOCO","US-MIDW-MISO","US-TEX-ERCO","US-CENT-SWPP","US-NW-NEVP","US-NW-BPAT"],{"b200":1.0},{"h200":1.0},null,null,null,null,"CoreWeave",{"tier":"D","pts":7,"max":39,"pct":17.9},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":3,"model_size":1,"embodied":4}],
 ["DeepInfra","deepinfra","reported",[1.15,1.25,1.4],"class:neocloud_colo",["US-CAL-CISO","US-NW-BPAT","US-NW-PACW","US-NW-PACE","US-SE-SOCO"],{"b200":0.5,"h200":0.5},{"h200":1.0},null,null,null,null,"DeepInfra",{"tier":"D","pts":6,"max":39,"pct":15.4},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":3,"model_size":1,"embodied":4}],
 ["Fireworks · us","fireworks/us","reported",[1.15,1.25,1.4],"class:neocloud_colo",["US-MIDW-MISO","US-MIDA-PJM","US-CAL-CISO","US-NW-BPAT","US-SE-SOCO","US-SW-AZPS"],{"b200":1.0},{"h200":1.0},null,null,null,null,"Fireworks",{"tier":"D","pts":6,"max":39,"pct":15.4},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":3,"model_size":1,"embodied":4}],
 ["Together · us","together/us","inferred",[1.15,1.25,1.4],"class:neocloud_colo",["@US"],{"b200":1.0},{"h200":1.0},null,null,null,GR_W["US"],"Together",{"tier":"D","pts":6,"max":39,"pct":15.4},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":3,"model_size":1,"embodied":4}],
 ["OpenAI (US + ERCOT BTM)","openai","inferred",[1.1,1.1733,1.3],"facility_scoped",["azure:eastus","azure:eastus2","US-TEX-ERCO"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,BTM_OAI,null,null,"OpenAI",{"tier":"C","pts":13,"max":54,"pct":24.1},{"energy":4,"grid":3,"location":3,"PUE":2,"hardware":4,"model_size":1,"embodied":4}],
 ["Groq","groq","official",[1.15,1.25,1.4],"class:neocloud_colo",["US-NW-AVA","US-MIDW-MISO","US-TEX-ERCO","CA-BC","CA-QC","CA-AB","FI","GB","AU-NSW","SA"],{"h100":1.0},{"h100":1.0},"Groq LPU (v1 14nm / Groq 3)",null,null,null,"Groq",{"tier":"B","pts":14,"max":39,"pct":35.9},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":4,"model_size":1,"embodied":4}],
 ["Cerebras","cerebras","official",[1.15,1.25,1.4],"class:neocloud_colo",["US-CAL-CISO","US-TEX-ERCO","US-CENT-SWPP","US-MIDW-MISO","CA-QC"],{"h100":1.0},{"h100":1.0},"Cerebras CS-3 (WSE-3)",null,null,null,"Cerebras",{"tier":"D","pts":7,"max":39,"pct":17.9},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":4,"model_size":1,"embodied":4}],
 ["SambaNova","sambanova","inferred",[1.15,1.25,1.4],"class:neocloud_colo",["US-CAL-CISO","JP"],{"h100":1.0},{"h100":1.0},"SambaNova SN40L RDU",null,null,null,"SambaNova",{"tier":"D","pts":6,"max":39,"pct":15.4},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":4,"model_size":1,"embodied":4}],
 ["Tenstorrent","tenstorrent","declared",[1.15,1.25,1.4],"class:neocloud_colo",["@US"],{"h100":1.0},{"h100":1.0},"Tenstorrent Galaxy (Wormhole/Blackhole)",null,null,GR_W["US"],"Tenstorrent",{"tier":"F","pts":2,"max":39,"pct":5.1},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":4,"model_size":1,"embodied":4}],
 ["xAI (TVA + BTM gas)","xai","reported",[1.1,1.18,1.3],"class:ai_factory",["US-TEN-TVA"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,BTM_XAI,null,null,"xAI",{"tier":"F","pts":6,"max":54,"pct":11.1},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":4,"model_size":1,"embodied":4}],
 ["Alibaba (SG)","alibaba","unknown",[1.18,1.22,1.26],"class:chinese_hyperscale",["@GLOBAL"],{"h100":0.5,"h200":0.5},{"h100":1.0},null,null,null,GR_W["GLOBAL"],"Alibaba",{"tier":"A","pts":22,"max":54,"pct":40.7},{"energy":4,"grid":5,"location":5,"PUE":3,"hardware":3,"model_size":1,"embodied":4}],
 ["DeepSeek (H800)","deepseek","official",[1.18,1.22,1.26],"class:chinese_hyperscale",["CN"],{"h800":0.5,"ascend_910c":0.5},{"h800":0.5,"ascend_910c":0.5},null,null,null,null,"DeepSeek",{"tier":"B","pts":18,"max":54,"pct":33.3},{"energy":4,"grid":3,"location":3,"PUE":3,"hardware":3,"model_size":1,"embodied":4}],
 ["Chutes","chutes","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.15,"h100":0.35},{"h200":0.5,"b200":0.15,"h100":0.35},null,null,null,GR_W["GLOBAL"],"Chutes",{"tier":"F","pts":2,"max":39,"pct":5.1},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":3,"model_size":1,"embodied":4}],
 ["Scaleway Serverless · Paris","scaleway/paris","official",[1.1,1.25,1.54],"default_band",["FR"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,{"m":["google/gemma-4-26b-a4b-it","meta-llama/llama-3.3-70b-instruct","qwen/qwen3.5-397b-a17b","openai/gpt-oss-120b"],"n":{},"d":"2026-12-30"},null,"Scaleway Serverless",null,{"energy":4,"grid":3,"location":3,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Relace","relace","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Relace",{"tier":"F","pts":2,"max":39,"pct":5.1},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Morph","morph","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Morph",{"tier":"F","pts":4,"max":39,"pct":10.3},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Wafer","wafer","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Wafer",{"tier":"D","pts":6,"max":39,"pct":15.4},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Particle AI","particle-ai","declared",[1.1,1.25,1.54],"default_band",["US-MIDA-PJM","US-MIDW-MISO","US-TEX-ERCO","US-SE-SOCO","US-SW-AZPS","US-NW-BPAT","US-NW-PACW","US-NW-PACE","US-CENT-SWPP","US-CAL-CISO","US-TEN-TVA","US-NW-NEVP","US-NY-NYIS","US-NE-ISNE","TH"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,null,"Particle AI",{"tier":"F","pts":4,"max":39,"pct":10.3},{"energy":4,"grid":3,"location":3,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["InferenceNet","inference-net","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"InferenceNet",{"tier":"D","pts":6,"max":39,"pct":15.4},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Sail Research","sail-research","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Sail Research",{"tier":"F","pts":4,"max":39,"pct":10.3},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Pareto Inference","pareto-inference","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Pareto Inference",{"tier":"F","pts":2,"max":39,"pct":5.1},{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Pearl Research","pearl-research","declared",[1.1,1.25,1.54],"default_band",["US-MIDA-PJM","US-MIDW-MISO","US-TEX-ERCO","US-SE-SOCO","US-SW-AZPS","US-NW-BPAT","US-NW-PACW","US-NW-PACE","US-CENT-SWPP","US-CAL-CISO","US-TEN-TVA","US-NW-NEVP","US-NY-NYIS","US-NE-ISNE","DE","CZ","ES","SE-SE2","SE-SE3","IL","AU-NSW","AU-VIC","AU-QLD","AU-SA","AU-WA","AU-TAS","AU-NT"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,null,"Pearl Research",{"tier":"F","pts":4,"max":39,"pct":10.3},{"energy":4,"grid":3,"location":3,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Claude Platform on AWS","claude-on-aws","unknown",[1.08,1.25,1.54],"scenario_union",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Claude Platform on AWS",null,{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["ModelRun","modelrun","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"ModelRun",null,{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}],
 ["Modular","modular","unknown",[1.1,1.25,1.54],"default_band",["@GLOBAL"],{"h200":0.5,"b200":0.5},{"h100":0.8,"b200":0.2},null,null,null,GR_W["GLOBAL"],"Modular",null,{"energy":4,"grid":5,"location":5,"PUE":4,"hardware":4,"model_size":1,"embodied":4}]
].map(([name,tag,conf,pueBand,pueSrc,z,hwMoe,hwDen,chip,btm,serves,zw,provider,disclosure,quality],idx)=>{
 const raw=P(z);const zones=[...new Set(raw.map(x=>CLOUD[x]||x))];
 const puePub=pueSrc.startsWith("published");
 return{idx,name,provider,disclosure,quality,tag,conf,pue:pueBand[1],pueBand,pueSrc,puePub,zones,zw,hwMoe,hwDen,chip,btm,serves,src:raw};
});
const PROC={"amazon-bedrock/eu-north-1":{"m":"annual","claim":"100% annual renewable match across Amazon (own projects, grid renewables, and unbundled certificates when projects fall short)","yr":2025,"src":"https://sustainability.aboutamazon.com/2025-renewable-energy-assurance.pdf","cfe":false},"nebius/eu-north1":{"m":"annual","claim":"100% renewable electricity in Iceland, France and the UK; Finland moving from 95% low-carbon to 100% (annual)","yr":2025,"src":"https://nebius.com/newsroom/nebius-publishes-2025-sustainability-report-outlining-blueprint-for-scaling-responsibly","cfe":false},"mistral/eu":{"m":"none","claim":"no renewable purchases disclosed; publishes a per-reply lifecycle estimate instead","yr":2025,"src":"https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai","cfe":false},"amazon-bedrock/eu-west-1":{"m":"annual","claim":"100% annual renewable match across Amazon (own projects, grid renewables, and unbundled certificates when projects fall short)","yr":2025,"src":"https://sustainability.aboutamazon.com/2025-renewable-energy-assurance.pdf","cfe":false},"google-vertex/europe-west4":{"m":"hourly","claim":"100% annual renewable match; hourly carbon-free energy about 65% fleet-wide (2025), published per Cloud region","yr":2025,"src":"https://sustainability.google/files/6b09a7cbecbf228f4d30ad089301578eb599425e/alphabet-fy2025-environmental-indicators-assurance-letter.pdf","cfe":true},"google-vertex/us":{"m":"hourly","claim":"100% annual renewable match; hourly carbon-free energy about 65% fleet-wide (2025), published per Cloud region","yr":2025,"src":"https://sustainability.google/files/6b09a7cbecbf228f4d30ad089301578eb599425e/alphabet-fy2025-environmental-indicators-assurance-letter.pdf","cfe":true},"google-ai-studio/global":{"m":"hourly","claim":"100% annual renewable match; hourly carbon-free energy about 65% fleet-wide (2025), published per Cloud region","yr":2025,"src":"https://sustainability.google/files/6b09a7cbecbf228f4d30ad089301578eb599425e/alphabet-fy2025-environmental-indicators-assurance-letter.pdf","cfe":true},"amazon-bedrock/us":{"m":"annual","claim":"100% annual renewable match across Amazon (own projects, grid renewables, and unbundled certificates when projects fall short)","yr":2025,"src":"https://sustainability.aboutamazon.com/2025-renewable-energy-assurance.pdf","cfe":false},"azure/global":{"m":"annual","claim":"100% annual renewable match across Microsoft (PPAs and other long-term contracts; stopped spot purchases of unbundled certificates in February 2025)","yr":2025,"src":"https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/2026-Microsoft-Environmental-Data-Fact-Sheet-PDF.pdf","cfe":false},"crusoe":{"m":"annual","claim":"100% annual renewable match for Crusoe Cloud (virtual PPAs, certificates, direct supply in Iceland and Norway)","yr":2025,"src":"https://www.crusoe.ai/resources/blog/crusoes-2025-impact-report","cfe":false},"coreweave":{"m":"unknown","claim":"describes power as 'non-emitting' without saying how it is sourced","yr":2025,"src":"https://www.computing.co.uk/research/2026/sustainability-mirage-heart-of-neocloud","cfe":false},"openai":{"m":"none","claim":"no emissions inventory or renewable purchases published; hosts (Azure) claim annual matching","yr":2026,"src":"https://fortune.com/2026/08/12/ai-giants-are-quiet-on-climate-in-sign-of-post-esg-wall-street/","cfe":false},"xai":{"m":"none","claim":"no renewable purchases disclosed; runs on-site gas turbines","yr":2026,"src":"https://fortune.com/2026/08/12/ai-giants-are-quiet-on-climate-in-sign-of-post-esg-wall-street/","cfe":false}};
const CFE={"europe-west4":0.82,"us-central1":0.88,"us-east5":0.57},CFE_YEAR=2025,EF_GAS=490;
const TRAIN={"deepseek/deepseek-chat":{"g":[1.23e-06,7.454e-06,0.0001313],"by":"DeepSeek","t":1230.2,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"pre-training 2,664K + context extension 119K + post-training 5K H800-hours; excludes 'prior research and ablation experiments'","src":"https://arxiv.org/html/2412.19437v2"},"deepseek/deepseek-chat-v3":{"g":[1.23e-06,7.454e-06,0.0001313],"by":"DeepSeek","t":1230.2,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"pre-training 2,664K + context extension 119K + post-training 5K H800-hours; excludes 'prior research and ablation experiments'","src":"https://arxiv.org/html/2412.19437v2"},"deepseek/deepseek-chat-v3-0324":{"g":[1.23e-06,7.454e-06,0.0001313],"by":"DeepSeek","t":1230.2,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"0324 is further training of V3 with no published compute; V3's run is a lower bound","src":"https://arxiv.org/html/2412.19437v2"},"deepseek/deepseek-r1":{"g":[1.295e-06,7.847e-06,0.0001382],"by":"DeepSeek","t":1295.1,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"V3 final run plus R1 reinforcement learning; A100 preparatory stages and ablations not quantified","src":"https://www.nature.com/articles/s41586-025-09422-z"},"deepseek/deepseek-r1-0528":{"g":[1.295e-06,7.847e-06,0.0001382],"by":"DeepSeek","t":1295.1,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"0528 update compute not published; R1's figure is a lower bound","src":"https://www.nature.com/articles/s41586-025-09422-z"},"meta-llama/llama-3.1-405b-instruct":{"g":[8.93e-06,0.0002719,0.009542],"by":"Meta","t":8930.0,"n":[10000000000000.0,100000000000000.0,1000000000000000.0],"scope":"final run; experiments not stated","src":"https://huggingface.co/meta-llama/Llama-3.1-405B"},"meta-llama/llama-3.1-70b-instruct":{"g":[2.04e-06,1.242e-05,0.000218],"by":"Meta","t":2040.0,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"final run; experiments not stated","src":"https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct"},"meta-llama/llama-3.1-8b-instruct":{"g":[4.2e-07,2.558e-06,4.488e-05],"by":"Meta","t":420.0,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"final run; Meta's 'total GPU time required for training each model'; experiments not stated","src":"https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct"},"meta-llama/llama-3.3-70b-instruct":{"g":[2.04e-06,1.242e-05,0.000218],"by":"Meta","t":2040.0,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"inherits the Llama 3.1 70B base run; 3.3 post-training compute not separated","src":"https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct"},"meta-llama/llama-4-maverick":{"g":[6.45e-07,3.932e-06,6.894e-05],"by":"Meta","t":645.0,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"pre-training only; the Behemoth teacher it was distilled from is not reported","src":"https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct"},"meta-llama/llama-4-scout":{"g":[1.354e-06,8.254e-06,0.0001447],"by":"Meta","t":1354.0,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"pre-training only; the Behemoth teacher it was distilled from is not reported","src":"https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E"},"openai/gpt-oss-120b":{"g":[6.88e-07,4.182e-06,7.347e-05],"by":"OpenAI","t":688.0,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"'the training run'; whether CoT-RL post-training is included is not stated","src":"https://arxiv.org/html/2508.10925"},"openai/gpt-oss-20b":{"g":[6.88e-08,4.182e-07,7.347e-06],"by":"OpenAI","t":68.8,"n":[100000000000000.0,500000000000000.0,1000000000000000.0],"scope":"as gpt-oss-120b","src":"https://arxiv.org/html/2508.10925"}};
const CONF=[["official",17,"var(--teal)"],["declared",30,"color-mix(in srgb,var(--teal) 55%,var(--bg))"],["reported",5,"color-mix(in srgb,var(--teal) 25%,var(--bg))"],["inferred",15,"color-mix(in srgb,var(--teal) 12%,var(--bg))"],["unknown",20,"transparent;box-shadow:inset 0 0 0 1px var(--mute)"]];
const PARETO_NUM={"claude-4.5-opus":{"cProxy":false,"cache":95.0,"ciHi":80.6,"ciLo":73.0,"cost":0.7539,"costS":0.9817,"outK":9.6,"reasK":2.4,"res":76.8,"res500":76.8,"turns":32.9},"claude-4.5-sonnet":{"cProxy":false,"cache":96.6,"ciHi":75.2,"ciLo":67.4,"cost":0.6579,"costS":0.9214,"outK":14.7,"reasK":3.0,"res":71.4,"res500":71.4,"turns":48.3},"deepseek-v3.2":{"act":43.04,"actG":395,"actProv":"AtlasCloud","actShare":98.3,"cProxy":false,"cache":67.8,"ciHi":73.8,"ciLo":65.8,"cost":0.4478,"costS":0.6398,"fi":7.27,"outK":26.9,"pfP":0,"pjm":52.49,"pjmHi":166.65,"pjmInf":52.49,"pjmLo":35.02,"reasK":15.9,"res":70.0,"res500":70.0,"tier":1,"turns":87.4,"usageCov":98.7},"deepseek-v3.2-reasoner":{"act":174.28,"actG":525,"actProv":"DeepSeek","actShare":null,"cProxy":false,"cache":96.5,"ciHi":64.0,"ciLo":55.8,"cost":0.0281,"costS":0.0468,"fi":9.36,"outK":52.1,"pfP":0,"pjm":67.57,"pjmHi":214.52,"pjmInf":67.57,"pjmLo":45.08,"reasK":43.4,"res":60.0,"res500":60.0,"tier":1,"turns":46.4,"usageCov":100.0},"devstral-2512":{"act":256.24,"actG":395,"actProv":"Mistral","actShare":null,"cProxy":false,"cache":0.0,"ciHi":58.2,"ciLo":49.6,"cost":0.676,"costS":1.2565,"fi":32.95,"outK":16.1,"pfP":0,"pjm":237.78,"pjmHi":395.98,"pjmInf":33.46,"pjmLo":154.48,"reasK":0.0,"res":53.8,"res500":53.8,"tier":4,"turns":75.1,"usageCov":100.0},"devstral-small-2512":{"act":82.58,"actG":395,"actProv":"Mistral","actShare":null,"cProxy":false,"cache":0.0,"ciHi":60.8,"ciLo":52.0,"cost":0.238,"costS":0.422,"fi":10.62,"outK":16.2,"pfP":0,"pjm":76.64,"pjmHi":126.58,"pjmInf":10.54,"pjmLo":50.04,"reasK":0.0,"res":56.4,"res500":56.4,"tier":4,"turns":86.9,"usageCov":100.0},"gemini-3-flash":{"cProxy":false,"cache":72.4,"ciHi":79.6,"ciLo":72.0,"cost":0.356,"costS":0.4696,"outK":20.1,"reasK":15.1,"res":75.8,"res500":75.8,"turns":56.1},"glm-4.6":{"act":15.72,"actG":497,"actProv":"Z.AI","actShare":null,"cProxy":false,"cache":83.5,"ciHi":59.8,"ciLo":51.0,"cost":0.0966,"costS":0.1744,"fi":2.14,"outK":8.7,"pfP":0,"pjm":15.45,"pjmHi":33.12,"pjmInf":15.45,"pjmLo":8.56,"reasK":0.0,"res":55.4,"res500":55.4,"tier":3,"turns":49.3,"usageCov":100.0},"glm-5":{"act":26.92,"actG":395,"actProv":"Novita","actShare":40.3,"cProxy":false,"cache":87.6,"ciHi":76.6,"ciLo":68.8,"cost":0.5344,"costS":0.7341,"fi":6.26,"outK":13.9,"pfP":3,"pjm":45.21,"pjmHi":159.4,"pjmInf":45.21,"pjmLo":31.28,"reasK":4.7,"res":72.8,"res500":72.8,"tier":2,"turns":76.0,"usageCov":99.8},"gpt-5-mini":{"cProxy":false,"cache":45.6,"ciHi":60.4,"ciLo":52.0,"cost":0.0472,"costS":0.084,"outK":4.2,"reasK":1.7,"res":56.2,"res500":56.2,"turns":20.1},"gpt-5.2":{"cProxy":false,"cache":83.0,"ciHi":76.8,"ciLo":68.8,"cost":0.4736,"costS":0.6505,"outK":13.4,"reasK":9.7,"res":72.8,"res500":72.8,"turns":35.0},"kimi-k2-thinking":{"act":23.39,"actG":497,"actProv":"Moonshot AI","actShare":null,"cProxy":false,"cache":0.0,"ciHi":67.6,"ciLo":59.0,"cost":0.4383,"costS":0.6913,"fi":3.18,"outK":14.9,"pfP":0,"pjm":22.98,"pjmHi":91.06,"pjmInf":11.03,"pjmLo":15.68,"reasK":0.0,"res":63.4,"res500":63.4,"tier":2,"turns":46.8,"usageCov":100.0},"kimi-k2.5":{"act":8.0,"actG":497,"actProv":"Moonshot AI","actShare":29.7,"cProxy":false,"cache":90.7,"ciHi":74.8,"ciLo":66.8,"cost":0.1466,"costS":0.207,"fi":1.09,"outK":9.4,"pfP":1,"pjm":7.86,"pjmHi":31.25,"pjmInf":7.86,"pjmLo":5.36,"reasK":3.6,"res":70.8,"res500":70.8,"tier":2,"turns":49.4,"usageCov":96.5},"minimax-m2":{"act":34.21,"actG":395,"actProv":"Novita","actShare":25.0,"cProxy":false,"cache":0.0,"ciHi":65.4,"ciLo":56.6,"cost":0.4283,"costS":0.7021,"fi":6.37,"outK":37.1,"pfP":0,"pjm":45.98,"pjmHi":266.28,"pjmInf":45.98,"pjmLo":25.08,"reasK":26.7,"res":61.0,"res500":61.0,"tier":1,"turns":74.1,"usageCov":100.0},"minimax-m2.5":{"act":6.22,"actG":416,"actProv":"Minimax","actShare":44.8,"cProxy":false,"cache":94.7,"ciHi":79.4,"ciLo":72.0,"cost":0.0733,"costS":0.0967,"fi":0.97,"outK":11.6,"pfP":100,"pjm":6.98,"pjmHi":40.8,"pjmInf":6.98,"pjmLo":3.77,"reasK":4.2,"res":75.8,"res500":75.8,"tier":1,"turns":60.4,"usageCov":100.0}},PARETO_CASC_NUM={"c:dev-mm":{"act":57.51,"costS":0.3488,"dG":724.3,"dRes":4.6,"esc":44,"fi":7.97,"nG":61.71,"nRes":74.7,"pjm":57.51,"res":80.4},"c:mm-ds":{"act":20.16,"costS":0.2554,"dG":-61.6,"dRes":9.8,"esc":24,"fi":2.79,"nG":24.81,"nRes":77.0,"pjm":20.16,"res":79.8},"c:mm-glm5":{"act":19.74,"costS":0.312,"dG":-56.3,"dRes":8.2,"esc":24,"fi":2.74,"nG":23.36,"nRes":78.3,"pjm":19.74,"res":81.0},"c:mm-kimi":{"act":9.02,"costS":0.1555,"dG":14.7,"dRes":8.2,"esc":24,"fi":1.25,"nG":9.78,"nRes":76.7,"pjm":9.02,"res":79.0}};
// <<< END GENERATED CONSTANTS <<<
const REG=[["Europe",["IS","NO","SE-SE2","SE-SE3","PT","FR","FI","BE","ES","GB","NL","IE","IT","DE","CZ","PL"]],["North America",Object.keys(ZI).filter(z=>/^(US|CA)-/.test(z))],["Asia-Pacific, Middle East",["IL","SG","TH","CN","SA","KR","MY-WM","ID","JP","IN","TW",...Object.keys(ZI).filter(z=>z.startsWith("AU-"))]]];
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
function wMean(zones,vals,wMap){
 if(!vals.length)return 0;
 if(wMap&&zones.length===vals.length){
  let s=0,t=0,ok=true;
  for(let i=0;i<zones.length;i++){const w=wMap[zones[i]];if(!(w>0)){ok=false;break}s+=w*vals[i];t+=w}
  if(ok&&t>0)return s/t;
 }
 return mean(vals);
}
// Grid intensities in g CO2e/kWh, before any procurement accounting.
function gridBand(p){
 const zs=p.zones.map(z=>{
  const [lo,md,hi]=blendZone(z,p.btm);
  return{z,raw:ZI[z],lo,md,hi,blended:!!p.btm?.zones.has(z)};
 });
 const span=ANNUAL_SPAN.includes(p.provider)?Object.values(ZI):[];
 return {zs,alternative:PUE_ALTERNATIVES[p.provider],
  lo:Math.min(...span,...zs.map(x=>x.lo)),hi:Math.max(...span,...zs.map(x=>x.hi)),
  md:wMean(p.zones,zs.map(x=>x.md),p.zw)};
}
// estimateIT gives IT Wh and embodied mg. Report meter Wh and grams separately.
function meterFootprint(it,pue,grid){
 const whMid=it.itMid*pue[1];
 let [whLo,whHi]=combineLogRss(whMid,[[it.itLo,it.itMid,it.itHi],pue]);
 const usageMid=whMid*grid.md/1000;
 let [usageLo,usageHi]=combineLogRss(usageMid,[[whLo,whMid,whHi],[grid.lo,grid.md,grid.hi]]);
 if(grid.alternative){
  const other=meterFootprint(it,grid.alternative,{...grid,alternative:null});
  whLo=Math.min(whLo,other.whLo);whHi=Math.max(whHi,other.whHi);
  usageLo=Math.min(usageLo,other.usageLo);usageHi=Math.max(usageHi,other.usageHi);
 }
 return {whLo,whMid,whHi,usageLo,usageMid,usageHi,emb:it.emb/1000,embLo:it.embLo/1000,embHi:it.embHi/1000};
}
// The hybrid_moe label also covers sliding-window models without recurrent state.
function cacheRecompute(m,p,out,u,c,gen,hwSel,reg,grid){
 if(!c||m[1]!=="qwen/qwen3.5-397b-a17b")return null;
 return meterFootprint(estimateIT(m,p,out,u+c,0,gen,hwSel,reg),p.pueBand,grid);
}
function estimateQuality(it,quality){
 const embodied=it.hw.nonGpu?quality.embodied:Math.max(...Object.keys(it.hw.w).map(k=>HW[k].embQuality));
 return {...quality,energy:DQ_ENERGY[it.tier],embodied,hardware:DQ_HW_OVERRIDE[it.hw.src]??quality.hardware,
  model_size:DQ_SIZE[it.sizeSource]};
}
// A custom size retains any published architecture. A closed-model sweep
// already varies size and should not be widened a second time.
function sizedModel(id,total,active,known=null,sweep=false){
 if(known){
  const m=known.slice();
  // Benchmarks describe the published size, so keep it as the reference.
  m[2]=total;m[3]=active;m[10]="user_override";m[12]=[known[2],known[3]];
  // A dense model given a MoE size takes the MoE context default, unless its own was measured.
  if(active<.99*total&&m[5]==="dense"){
   m[5]="gqa_moe";
   if(m[6]===SIZE_CONTEXT.dense)m[6]=SIZE_CONTEXT.gqa_moe;
  }
  return m;
 }
 const moe=active<.99*total,arch=moe?"gqa_moe":"dense";
 const [low,scale,high]=SIZE_KV[arch];
 const size=moe?Math.max(1,active):Math.sqrt(Math.max(1,total));
 const kv=Math.max(low,Math.min(high,scale*size));
 return [id,id,total,active,16,arch,SIZE_CONTEXT[arch],kv,null,null,"user_estimated",sweep];
}
function combineSizeBands(sizeLo,serveLo,mid,serveHi,sizeHi){
 if(mid<=0)return[serveLo,serveHi];
 const width=x=>x>0?Math.abs(Math.log(x/mid)):0;
 return [mid*Math.exp(-Math.hypot(width(sizeLo),width(serveLo))),
  mid*Math.exp(Math.hypot(width(sizeHi),width(serveHi)))];
}
const med=a=>{const s=[...a].sort((x,y)=>x-y),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2};
const sig=(x,n=2)=>{if(!isFinite(x))return"–";if(x===0)return"0";const d=Math.max(0,n-1-Math.floor(Math.log10(Math.abs(x))));return x.toLocaleString("en",{maximumFractionDigits:Math.min(d,6),minimumFractionDigits:0})};
const gpusFor=(t,q)=>2**Math.ceil(Math.log2(Math.max(1,Math.ceil(1.2*t*q/8/80))));
const fE=(a,b=64)=>A*Math.exp(BE*b)*a+G;
function blendZone(z,btm){
 const ig=ZI[z];if(!btm||!btm.zones.has(z))return[ig,ig,ig];
 const ef=DIRECT_Z.has(z)?btm.efDir:btm.efLife,fm=(btm.f[0]+btm.f[1])/2;
 const cm=fm*ef[1]+(1-fm)*ig;
 // Bilinear in (share, factor): extremes lie on all four corners, not only the diagonals.
 const cs=[];for(const f of btm.f)for(const e of[ef[0],ef[2]])cs.push(f*e+(1-f)*ig);
 return[Math.min(...cs,cm),cm,Math.max(...cs,cm)];
}
// Provider renewable contracts: accounting overlay, never the headline (see method card).
function cfeIntensity(ig,c){const lo=(1-c)*ig;return[lo,Math.max(lo,Math.min(ig,(1-c)*Math.max(ig,EF_GAS)))]}
function contractView(p,r){
 const pr=PROC[p.tag];if(!pr)return null;
 const raw=[...new Set(p.src)];let h=null;
 if(pr.cfe&&raw.length&&raw.every(z=>z.startsWith("gcp:")&&CFE[z.slice(4)]!=null&&ZI[CLOUD[z]||z]!=null)){
  const ls=[],ms=[];
  for(const z of raw){const[lo,md]=cfeIntensity(ZI[CLOUD[z]||z],CFE[z.slice(4)]);ls.push(lo);ms.push(md)}
  const iLo=Math.min(...ls),iMd=mean(ms),iHi=Math.max(...ms),gMid=iMd*r.meter;
  const[gLo,gHi]=combineLogRss(gMid,[[r.meterLo,r.meter,r.meterHi],[iLo,iMd,iHi]]);
  h={gLo,gMid,gHi,iLo,iHi,cfe:raw.map(z=>[z.slice(4),CFE[z.slice(4)]])};
 }
 return{...pr,h};
}
function modelCost(model,uncached,cached,output){
 const [promptRate,outputRate]=MODEL_PRICES[model];
 return(uncached*promptRate+cached*(MODEL_CACHE_READ[model]??promptRate)+output*outputRate)/1e6;
}
function predDur(act,out,u,c,q,Ls){
 const dec=out*(6.78e-4*act+3.12e-4*64+1.94e-2);
 const cm=u>0?1+(2*c+u)/Ls:1;
 const ps=q>=16?1:0.5;
 return dec+u*cm*(2*act*1e9*ps)/(0.35*989e12);
}
const denseDecJ=(p,qb=16,b=64)=>(D_AW*p*(QBYTES[qb]||qb/8))/Math.max(b,1)+D_C*p;
function moeWeightGb(tot,act,E,k,bExp,bDen,b=64,mode="skewed"){
 const pExp=Math.max(0,(tot-act)*E/Math.max(E-k,1)),pDen=Math.max(0,tot-pExp);
 const bEff=mode==="skewed"?1.44*(Math.max(b,1)**0.62):Math.max(b,1);
 const cov=1-(1-Math.min(k/Math.max(E,1),1))**bEff;
 return pDen*bDen+cov*pExp*bExp;
}
function moeDecJRaw(tot,act,r,qb=null,b=64,mode="skewed"){
 const[E,k,bExpDef,bDenDef]=r;
 const bExp=qb!==null?(QBYTES[qb]||qb/8):bExpDef,bDen=qb!==null?(qb<=4?2.0:bExp):bDenDef;
 return(D_AW*moeWeightGb(tot,act,E,k,bExp,bDen,b,mode))/Math.max(b,1)+D_C*act;
}
function hwMult(g,isMoe,qb=16){
 const sp=HW[g];if(!sp)return[1,1,1];
 const a=isMoe?sp.moe:sp.dense;
 return[a[0],a[1],a[2]];
}
// Mean attended KV bytes per decode step: global layers grow with context, sliding-window layers cap at the window.
function kvAttBytes(kvB,kvL,l0,o){
 l0=Math.max(0,l0);o=Math.max(0,o);
 let att=kvB*(l0+0.5*o);
 if(kvL&&kvL[0]>0&&kvL[1]>0){
  const w=kvL[1],l1=l0+o;let mm;
  if(o<=0)mm=Math.min(l0,w);else if(l1<=w)mm=l0+0.5*o;else if(l0>=w)mm=w;else mm=(0.5*(w*w-l0*l0)+w*(l1-w))/o;
  att+=kvL[0]*mm;
 }
 return att;
}
function physH100(m,out,u,c,gen,b,mfu=0.50,cr=0.05,qBits=m[4],useEco=false,rMode="skewed"){
 const g=gpusFor(m[2],qBits),isDen=m[3]>=0.99*m[2],rt=m[8];
 const cmP=u>0?1+(2*c+u)/m[6]:1,lBar=c+u+0.5*out,kvB=m[7],kvL=m[9]||null;
 const kvAtt=kvAttBytes(kvB,kvL,c+u,out),kvAttRef=kvAttBytes(kvB,kvL,ML_REF_CTX,0);
 const useMlDen=isDen&&m[2]>=D_MIN_B&&!useEco,useRtMoe=!isDen&&!!rt&&!useEco;
 let dec,cmD;
 if(useMlDen){
  const baseJ=denseDecJ(m[2],qBits,b);
  const decJ=Math.max(0.85*baseJ,baseJ+KV_BETA*(kvAtt-kvAttRef)/1e9);
  cmD=baseJ>0?decJ/baseJ:1;
  dec=out*decJ/3600;
 }else if(useRtMoe){
  const baseJ=KAPPA_MOE*moeDecJRaw(m[2],m[3],rt,qBits,b,rMode);
  const decJ=Math.max(0.85*baseJ,baseJ+KV_BETA*(kvAtt-kvAttRef)/1e9);
  cmD=baseJ>0?decJ/baseJ:1;
  dec=out*decJ/3600;
 }else{
  const baseJ=g*fE(m[3],b)*3600;
  const decJ=baseJ+KV_BETA*Math.max(0,kvAtt)/1e9;
  cmD=baseJ>0?decJ/baseJ:1;
  dec=out*decJ/3600;
 }
 const ps=qBits>=16?1:0.5,elin=PRE_WH_B*m[3]*ps*(0.50/mfu);
 let preComp;
 if(useMlDen){
  const uFold=Math.min(u,ML_FOLD_IN*out);
  const qTok=(m[6]>0&&u>0)?(((c+u)**2-c**2)/m[6]):0;
  preComp=elin*(Math.max(0,u-uFold)+qTok);
 }else{
  preComp=elin*u*cmP;
 }
 const preCache=elin*cr*c,pre=preComp+preCache;
 const gpu=dec+pre;
 // Server = host base for the request's share of server time + slope on GPU energy (tc.energy).
 const server=(useMlDen||useRtMoe)?(gpu*IT_RATIO[1]):(SRV_SLOPE*gpu+gen/3600*SRV_BASE_W*(g/8)/b);
 const rest=server-gpu;
 return{g,dec,pre,preCache,gpu,rest,server,cmP,cmD,emb:gen/(b*LIFE)*((g/8)*SRV_EMB_KG+g*GPU_EMB_KG*INFRA_UP[1])*1e6};
}
function hwEmbProfile(tot,qb,weights,p=null,isNonGpu=false){
 const memReq=1.2*tot*qb/8;
 if(isNonGpu&&p&&NON_GPU_EMB[p.tag]){
  const b=NON_GPU_EMB[p.tag],slots=2**Math.ceil(Math.log2(Math.max(1,Math.ceil(memReq/80))));
  return[slots,slots*b[1],slots*b[0],slots*b[2],5.0,0]; // whole systems, so no uplift on top
 }
 let avgG=0,embKg=0,infKg=0;const lifeYrs=[];
 for(const[g,wt]of Object.entries(weights||{h100:1})){
  const sp=HW[g]||{};
  const memGb=sp.memGb||80,gKg=sp.gpuEmbKg??GPU_EMB_KG,sKg=sp.srvEmbKg??SRV_EMB_KG;
  const gpus=2**Math.ceil(Math.log2(Math.max(1,Math.ceil(memReq/memGb))));
  avgG+=wt*gpus;
  embKg+=wt*((gpus/8)*sKg+gpus*gKg);
  if(!sp.allIn)infKg+=wt*gpus*gKg;
  if(sp.lifeYr)lifeYrs.push(sp.lifeYr);
 }
 let lifeYr=5.0;
 if(lifeYrs.length)lifeYr=med(lifeYrs);
 else if(p){
  const pLow=(p.provider||p.name||"").toLowerCase();
  if(PROV_LIFE[pLow])lifeYr=PROV_LIFE[pLow];
 }
 return[avgG,embKg+infKg*(INFRA_UP[1]-1),embKg+infKg*(INFRA_UP[0]-1),embKg+infKg*(INFRA_UP[2]-1),lifeYr,infKg];
}
function tokenSplit(e,tot,inTok,outTok){
 const pre=Math.min(1,Math.max(0,e.preFrac)),out=1-pre;
 const unc=tot*pre*(1-e.crShare),cac=tot*pre*e.crShare,gen=tot*out;
 return{unc,cac,gen,inMt:inTok>0?(unc+cac)/inTok*1e6:null,outMt:outTok>0?gen/outTok*1e6:null};
}
// The modelled energy and speed cannot both be right when they imply more power than the GPUs can draw.
function powerWarning(m,it){
 const share=it.source==="tier3_moe_routing_physics"||it.source==="tier5_parametric_h100_fallback"&&m[10]!=="user_override"?POWER_SHARE[m[1]]?.[it.bMid]:0;
 return share?`Check this estimate: its modelled energy and speed imply ${Math.round(share*100)}% of the GPUs' power limit at batch ${it.bMid}, which a server cannot sustain. The energy is probably too high.`:null;
}
// Electricity if the server were busy, moderately or lightly loaded. Readings include idle power, so the default allowance comes off first.
// Chips our load readings can speak for, as GPU_CHIP_PREFIXES in Python. TPUs, Trainium and Ascend are not among them.
const GPU_CHIP_PREFIXES=["h1","h2","h8","b2","b3","gb","vr","mi3","mi4","a100","l4","rtx"];
function onGpus(hw){
 return!hw.nonGpu&&String(hw.cls).replace(/^(class|mix):/,"").split("+").every(chip=>GPU_CHIP_PREFIXES.some(x=>chip.startsWith(x)));
}
function loadScenarios(use,reg="single_node",gpus=true){
 if(reg!=="single_node"||!gpus)return[];
 return LOAD_SCENARIOS.map(([key,label,lo,hi,where])=>({key,label,where,lo:use/IDLE[1]*lo,hi:use/IDLE[1]*hi}));
}
// The full-server forecast covers a few models on eight-GPU servers, at the benchmark's own request size. Null when it has nothing.
function fullServerForecast(modelId,gpu){
 const key=Object.keys(SERVER_PROFILES).find(k=>SERVER_PROFILES[k].model===modelId&&SERVER_PROFILES[k].gpu===gpu&&SERVER_PROFILES[k].mode==="Server");
 return key?{...estimateServer(key),prompt:SERVER_PROFILES[key].prompt,output:SERVER_PROFILES[key].output,bits:SERVER_PROFILES[key].bits}:null;
}
function loadCouldReverse(lowG,highG){
 // The router's rule: a lead no larger than the spread of our moderate load readings is not a pick.
 const c=LOAD_SCENARIOS.find(s=>s[0]==="moderate");
 return lowG>0&&highG>0&&highG/lowG<=c[3]/c[2];
}
function erfApprox(x){
 const s=x<0?-1:1,ax=Math.abs(x),t=1/(1+0.3275911*ax);
 const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-ax*ax);
 return s*y;
}
function gridSpread(grid,p){
 // How far the provider's cleanest and dirtiest site, with their cooling, sit from the middle.
 const mid=grid.md*p.pueBand[1];
 return[grid.lo*p.pueBand[0]/mid,grid.hi*p.pueBand[2]/mid];
}
function pairedProbLower(a,b){
 // The router's score (router.paired_prob_lower), on the totals the verdict shows. An open range cannot rank.
 const z=1.645;
 const sameIt=a.m[1]===b.m[1]&&a.e.hw.cls===b.e.hw.cls&&a.m[4]===b.m[4]&&a.cacheWarm===b.cacheWarm&&!a.e.hw.nonGpu;
 const spread=(lo,mid,hi)=>0<lo&&lo<=mid&&mid<=hi&&hi<Infinity?Math.max(Math.log(mid/lo),Math.log(hi/mid))/z:Infinity;
 const sigOf=r=>sameIt?spread(r.loI*r.p.pueBand[0],r.mdI*r.p.pueBand[1],r.hiI*r.p.pueBand[2]):spread(r.totLo,r.totMid,r.totHi);
 const load=sameIt&&a.p.tag!==b.p.tag?Math.log(UNSHARED_LOAD[2]/UNSHARED_LOAD[0])/(2*z):0;
 const s=Math.hypot(sigOf(a),sigOf(b),Math.SQRT2*load);
 if(!Number.isFinite(s)||!(a.totMid>0)||!(b.totMid>0))return 0.5;
 if(s<=1e-9)return a.totMid<b.totMid?1:(a.totMid>b.totMid?0:0.5);
 return 0.5*(1+erfApprox((Math.log(b.totMid/a.totMid)/s)/Math.SQRT2));
}
function comparisonLimit(low,high,regime){
 if(powerWarning(low.m,low.e)||powerWarning(high.m,high.e))return "one of these estimates needs more power than its chips can draw";
 // Why a good score is still not a pick (router._comparison_limits), or "". Worded to follow "it has the lower estimate, but".
 if(!onGpus(low.e.hw)||!onGpus(high.e.hw))return "we have no load readings for one of these chips";
 if([low,high].some(r=>NO_GRID_DATA.includes(r.p.provider)))return "one of these providers has sites we have no grid data for";
 if(regime!=="single_node")return "our load readings do not cover this serving mode";
 if((low.hiI>low.loI||high.hiI>high.loI)&&low.meter*low.hiI+low.e.emb>=high.meter*high.loI+high.e.emb)
  return "that depends on which of the provider’s sites answers";
 return loadCouldReverse(low.totMid,high.totMid)?"it could lose that lead if its server is quieter than the other one":"";
}
function combineLogRss(mid,factors){
 // Keeps zero endpoints: a zero low makes the combined low 0; a zero-mid factor keeps a positive high.
 let sL=0,sH=0,zLo=false,absHi=1,zMid=false;
 for(const[lo,m,hi]of factors){
  if(m>0){
   absHi*=m;
   if(lo<=0)zLo=true;else if(lo<m)sL+=Math.log(m/lo)**2;
   if(hi>m)sH+=Math.log(hi/m)**2;
  }else{zMid=true;absHi*=Math.max(hi,0)}
 }
 if(mid<=0)return[0,zMid?absHi*Math.exp(Math.sqrt(sH)):0];
 return[zLo?0:mid*Math.exp(-Math.sqrt(sL)),mid*Math.exp(Math.sqrt(sH))];
}
function rowItJ(r){
 const useIt=r[3]==="it",mult=useIt?1:((HW[r[0]]&&HW[r[0]].itRatio)||IT_RATIO[1]);
 const p25=r[4]*mult,p50=r[5]*mult,p75=r[6]*mult,k=1.645/0.6745;
 // p25-p75 widened to a 5-95% interval (lognormal) so every band shares one quantile basis.
 const lo=p50>0&&p25>0?p50*Math.pow(Math.min(p25,p50)/p50,k):Math.min(p25,p50),hi=p50>0?p50*Math.pow(Math.max(p75,p50)/p50,k):Math.max(p75,p50);
 // The middle is the reading at 64 requests at once, or the median where the sweep does not reach it.
 const mid=r[8]?r[8]*mult:p50;
 return[Math.min(lo,mid),mid,Math.max(hi,mid),useIt?"it_modeled":("gpu_measured_x"+mult.toFixed(2))];
}
function pickRow(rows,gpu,scen,qBits,targetHwMid=null,targetFp4=null,isMoe=true){
 // As in Python: MI325X rows stand for that chip only, and a chip's reading at the assumed precision comes first.
 let c=rows.filter(r=>gpu?r[0]===gpu:r[0]!=="mi325x");
 const exact=new Set(c.filter(r=>r[1]===qBits).map(r=>r[0]));
 c=c.filter(r=>!exact.has(r[0])||r[1]===qBits);
 if(!c.length)return null;
 const sc=c.filter(r=>r[2]===scen);if(sc.length)c=sc;
 const pm=c.filter(r=>r[1]===qBits);
 if(gpu&&pm.length)c=pm;
 else if(targetFp4===false&&pm.length)c=pm;
 const key=r=>{
  const g=r[0],known=HW[g]&&!HW[g].opt?1:0,hasIt=r[3]==="it"?1:0,ex=r[1]===qBits?1:0;
  if(targetHwMid!==null&&known){
   const sm=(isMoe?HW[g].moe:HW[g].dense)[1];
   const prox=Math.round(-Math.abs(Math.log(Math.max(sm,1e-6)/Math.max(targetHwMid,1e-6)))*1e4)/1e4;
   const fp4Ok=(targetFp4===null||targetFp4||r[1]>=8)?1:0;
   return[known,fp4Ok,prox,ex,hasIt,r[7]];
  }
  return[known,ex,hasIt,r[7]];
 };
 const cmp=(a,b)=>{const ka=key(a),kb=key(b);for(let i=0;i<ka.length;i++)if(kb[i]!==ka[i])return kb[i]-ka[i];return 0};
 return[...c].sort(cmp)[0];
}
function hwWeights(m,p,hwSel){
 const isMoe=m[3]<0.99*m[2],isLarge=isMoe&&m[2]>=100;
 if(hwSel!=="auto")return{w:{[hwSel]:1},cls:hwSel,src:"user",nonGpu:false};
 if(p.chip)return{w:{h100:1},cls:"non_gpu",src:"non_gpu_evidenced_proxy",nonGpu:true,nonGpuBand:NON_GPU_BANDS[p.tag]||[0.5,1.0,5.0]};
 const override=MODEL_HW[p.provider]?.[m[1]];
 const w=override||(isLarge?p.hwMoe:p.hwDen),ks=Object.keys(w);
 return{w,cls:ks.length===1?ks[0]:"mix:"+ks.sort().join("+"),src:override?"provider_model_override":p.hwSource||"provider_default",nonGpu:false};
}
function multBand(hw,isMoe,qb=16){
 if(hw.nonGpu)return hw.nonGpuBand||[0.5,1.0,5.0];
 let lo=0,md=0,hi=0;
 for(const[g,wt]of Object.entries(hw.w)){const a=hwMult(g,isMoe,qb);lo+=wt*a[0];md+=wt*a[1];hi+=wt*a[2]}
 return[lo,md,hi];
}
function providerKey(provider){
 const name=(provider||"").trim().toLowerCase();
 return Object.hasOwn(SERVICE_KEYS,name)?SERVICE_KEYS[name]:provider;
}
function unsupportedWorkload(model,provider,workload){
 if(workload&&!["text","autoregressive_text"].includes(workload))return workload;
 const id=(model||"").trim().toLowerCase(),key=providerKey(provider);
 const suffix=ROUTE_SUFFIXES.find(s=>id.endsWith(s));
 for(const name of [id,suffix?id.slice(0,-suffix.length):id]){
  if(Object.hasOwn(SPECIALIST_MODELS,name))return SPECIALIST_MODELS[name];
 }
 return Object.hasOwn(SPECIALIST_SERVICES,key)?SPECIALIST_SERVICES[key]:null;
}
function estimateIT(m,p,out,u,c,gen,hwSel,reg="single_node",batchOv=null){
 const reason=unsupportedWorkload(m[1],p.provider,p.workload);
 if(reason)throw new Error("Unsupported workload: "+reason+". The estimator covers text generation only.");
 const isMoe=m[3]<0.99*m[2],hw=hwWeights(m,p,hwSel),mb=multBand(hw,isMoe,m[4]);
 const useTwoDen=(!isMoe)&&m[2]>=D_MIN_B,useRtMoe=isMoe&&!!m[8];
 const useEco=(!isMoe)&&m[2]<D_MIN_B;
 const rg=REGIMES[reg]||REGIMES.single_node;
 const useRegime=useTwoDen||useRtMoe||["interactive","single_stream","agentic_single_stream"].includes(reg);
 let bMid=useRegime?rg[0]:64;
 let bLo=useRegime?rg[1][1]:64;
 let bHi=useRegime?rg[1][0]:8;
 if(batchOv){bMid=batchOv;bHi=Math.max(1,Math.floor(batchOv/2));bLo=batchOv<=256?Math.min(batchOv*2,256):batchOv*2}
 const pLo=physH100(m,out,u,c,gen,bLo,MFU[0],CREAD[0],m[4],useEco,"skewed");
 const pMid=physH100(m,out,u,c,gen,bMid,MFU[1],CREAD[1],m[4],useEco,"skewed");
 const pB8=physH100(m,out,u,c,gen,bHi,MFU[2],CREAD[2],m[4],useEco,"skewed");
 const pUni=useRtMoe?physH100(m,out,u,c,gen,bMid,MFU[1],CREAD[1],m[4],false,"uniform"):null;
 const p16=m[4]<16?physH100(m,out,u,c,gen,bMid,MFU[2],CREAD[2],16,useEco,"skewed"):null;
 const[hwGpus,hwEmbKg,hwEmbLo,hwEmbHi,hwLifeYr,hwInfraKg]=hwEmbProfile(m[2],m[4],hw.w,p,hw.nonGpu);
 const[,,,hwEmbHi16]=m[4]<16?hwEmbProfile(m[2],16,hw.w,p,hw.nonGpu):[hwGpus,hwEmbKg,hwEmbLo,hwEmbHi,hwLifeYr];
 const hwLifeS=hwLifeYr*365*24*3600;
 const embLo=(gen/(bLo*Math.max(LIFE_LO,hwLifeS)))*hwEmbLo*1e6*IDLE[0];
 const embMid=(gen/(bMid*hwLifeS))*hwEmbKg*1e6*IDLE[1];
 const embHi=Math.max(
  (gen/(bHi*LIFE_HI))*hwEmbHi*1e6,
  (gen/(bMid*LIFE_HI))*hwEmbHi*1e6*IDLE[2],
  m[4]<16?(gen/(bMid*LIFE_HI))*hwEmbHi16*1e6*IDLE[1]:0
 );
 const rows=IX_ROWS[m[1]]??IX_ROWS[IX_ALIASES[m[1]]];
 const ks=Object.keys(hw.w),targetFp4=ks.length?ks.every(g=>HW[g]&&HW[g].fp4):null;
 let tier=(hw.nonGpu||((!isMoe)&&m[2]<D_MIN_B))?5:4,useParam=false,lo=0,md=0,hi=0,pm=0,preShare=pMid.server>0?pMid.pre/pMid.server:0,ixHit=null;
 const rss=[];
 // Scale benchmark rows from the published size to any custom size (tc._transfer_empirical_row).
 let ref=m;
 if(m[12]){ref=m.slice();[ref[2],ref[3]]=m[12];if(!isMoe)ref[8]=null}
 const xfer=(r,scale)=>{
  const uR=r[2]==="1k/1k"?1000:8000,oR=1000,gR=predDur(ref[3],oR,uR,0,r[1],m[6]);
  const eR=physH100(ref,oR,uR,0,gR,64,0.50,0.05,r[1]),eA=physH100(m,out,u,c,gen,bMid,0.50,0.05,r[1]);
  const tr=eR.server>0?eA.server/eR.server:out/oR;
  const[j25,j50,j75,bl]=rowItJ(r);
  const k=(oR/3600)*tr*scale,md_=j50*k;
  return{lo:j25*k,md:md_,hi:j75*k,pm:md_*(eA.gpu>0?eA.pre/eA.gpu:0),gpu:bl.includes("gpu")};
 };
 const emp=scen=>{
  // The single-node sweeps cannot represent an expert-parallel fleet.
  if(reg==="large_ep")return null;
  if(rows&&!hw.nonGpu){
   const hits={};
   for(const g of ks){const r=pickRow(rows,g,scen,m[4],null,null,isMoe);if(r)hits[g]=r}
   if(Object.keys(hits).length===ks.length){
    let a=0,b=0,cc=0,d=0,hasGpu=false;
    for(const[g,wt]of Object.entries(hw.w)){const x=xfer(hits[g],1);a+=wt*x.lo;b+=wt*x.md;cc+=wt*x.hi;d+=wt*x.pm;if(x.gpu)hasGpu=true}
    return{tier:1,hit:hits[ks[0]],band:[a,b,cc],pm:d,extra:hasGpu?[IT_RATIO]:[]};
   }
   const sr=pickRow(rows,null,scen,m[4],mb[1],targetFp4,isMoe);
   if(sr&&HW[sr[0]]&&!HW[sr[0]].opt){
    const sm=hwMult(sr[0],isMoe,sr[1]),x=xfer(sr,mb[1]/sm[1]);
    return{tier:2,hit:sr,band:[x.lo,x.md,x.hi],pm:x.pm,extra:x.gpu?[mb,sm,IT_RATIO]:[mb,sm]};
   }
  }
  if(m[10]||hw.nonGpu||!isMoe||useRtMoe)return null;
  const ancs=[];const firstGpu=ks[0];
  for(const am of MODELS){
   const aRows=IX_ROWS[am[1]];if(!aRows||am[5]!==m[5])continue;
   const ar=pickRow(aRows,firstGpu,scen,m[4],null,null,true)||pickRow(aRows,null,scen,m[4],mb[1],targetFp4,true);
   if(ar&&HW[ar[0]]){
    const dist=Math.abs(Math.log(Math.max(m[3],0.5)/Math.max(am[3],0.5)))+0.5*Math.abs(Math.log(m[2]/am[2]));
    ancs.push([dist,am,ar]);
   }
  }
  if(!ancs.length)return null;
  ancs.sort((a,b)=>a[0]-b[0]);
  const[,am,ar]=ancs[0];
  const pScale=0.7*(m[3]/am[3])+0.3*(m[2]/am[2]),sm=hwMult(ar[0],true,ar[1]),x=xfer(ar,pScale*(mb[1]/sm[1]));
  return{tier:3,hit:ar,band:[x.lo,x.md,x.hi],pm:x.pm,extra:x.gpu?[[0.75,1.00,1.35],mb,IT_RATIO]:[[0.75,1.00,1.35],mb]};
 };
 // Blend the 1k- and 8k-input sweeps log-linearly in input length (continuous in prompt length);
 // if the 8k sweep sits below the 1k sweep, use their mean so extra input never lowers energy.
 const w8=Math.min(1,Math.max(0,Math.log(Math.max(u+c,1)/1000)/Math.log(8)));
 const e1=emp("1k/1k"),e8=emp("8k/1k");
 let E=null;
 if(e1&&e8&&e1.tier===e8.tier){
  const wb=e8.band[1]>=e1.band[1]?w8:0.5,bl=(a,b)=>(1-wb)*a+wb*b;
  E={...(w8>=0.5?e8:e1),band:[0,1,2].map(i=>bl(e1.band[i],e8.band[i])),pm:bl(e1.pm,e8.pm)};
 }else{
  const cs=[e1,e8].filter(Boolean);
  E=cs.length?cs.reduce((a,b)=>b.tier<a.tier?b:a):null;
 }
 if(E){
  tier=E.tier;ixHit=E.hit;[lo,md,hi]=E.band;pm=E.pm;
  rss.push([lo,md,hi],...E.extra);
 }
 if(tier>=4&&!m[10]&&!hw.nonGpu&&isMoe&&useRtMoe){tier=3;useParam=true}
 let itLo,itMid,itHi;
 if(tier>=4||useParam){
  itMid=pMid.server*mb[1]*IDLE[1];
  const pHi=Math.max(pB8.server,p16?p16.server:0);
  rss.push([pLo.server,pMid.server,pHi]);
  if(useTwoDen)rss.push(D_FIT);
  if(useRtMoe)rss.push(KAPPA_BAND);
  if(useTwoDen||useRtMoe)rss.push(IT_RATIO);
  if(pUni&&pMid.server>0&&pUni.server>pMid.server)rss.push([1,1,pUni.server/pMid.server]);
  rss.push(mb,IDLE);
 }else{
  itMid=md*IDLE[1];
  rss.push(IDLE);
  if(m[4]<16)rss.push([1,1,m[4]>=8?1.8:2.5]);
 }
 if(m[10]==="user_estimated"&&!m[11])rss.push(SIZE_BAND);
 if(reg==="agentic_single_stream"){
  itMid*=AGENTIC_HOST[1];
  rss.push(AGENTIC_HOST);
 }
 [itLo,itHi]=combineLogRss(itMid,rss);
 itLo=Math.min(itLo,itMid);itHi=Math.max(itHi,itMid);
 const activeMid=itMid/IDLE[1];
 const physics=reg==="large_ep"?"tier3_moe_routing_large_ep":"tier3_moe_routing_physics";
 const source=useParam?physics:[null,"tier1_empirical_exact","tier2_empirical_scaled","tier3_arch_interpolated","tier4_parametric_hw","tier5_parametric_h100_fallback"][tier];
 const method=tier>=4&&!useTwoDen&&!useRtMoe?"Legacy EcoLogits fallback (GPU-count scaled)":ENERGY_METHODS[source];
 return{source,method,tier,hw,mb,bMid,itLo,itMid,itHi,activeMid,idleAdd:itMid-activeMid,preMid:activeMid*preShare,decHostMid:activeMid*(1-preShare),cmP:pMid.cmP,cmD:pMid.cmD,g:pMid.g,hwGpus,hwEmbKg,hwLifeYr,hwInfraKg,emb:embMid,embLo,embHi,ixHit,crShare:pMid.pre>0?pMid.preCache/pMid.pre:0,
  sizeSource:m[10]||"published",preFrac:(tier>=4||useParam)?(pMid.gpu>0?pMid.pre/pMid.gpu:0):(md>0?pm/md:0)};
}

// Server scenarios have fixed workload shapes. They never inherit the chat sliders.
function estimateServer(key,aggregateTps=null,acW=null){
 if(!Object.hasOwn(SERVER_PROFILES,key))throw Error("Choose a supported server profile.");
 for(const n of [aggregateTps,acW]){
  if(n!==null&&(!Number.isFinite(n)||n<=0))throw Error("Enter a positive number for each reading.");
 }
 if(acW!==null&&aggregateTps===null)throw Error("Enter the whole server’s output tokens/s for the same time window as the power reading.");
 const x=SERVER_PROFILES[key],rate=aggregateTps??x.output_tps,watts=acW??x.watts;
 const source=acW!==null?"server_ac":aggregateTps!==null?"server_rate":"server_forecast";
 const factor=SERVER_SPREAD[source],seconds=x.output/rate,itMid=watts*seconds/3600;
 if(!(itMid>0&&Number.isFinite(itMid*factor)&&seconds>0&&Number.isFinite(seconds)))throw Error("Readings outside numerical range.");
 const gpu=x.gpu==="h100_nvl"?"h100":x.gpu;
 const [slots,kg,kgLo,kgHi,years]=hwEmbProfile(x.total,x.bits,{[gpu]:1});
 const life=years*365*86400,timeShare=seconds*8/slots*1e6;
 const speedFactor=aggregateTps===null?factor:1;
 return{source,method:ENERGY_METHODS[source],rate,watts,factor,itMid,itLo:itMid/factor,itHi:itMid*factor,
  emb:timeShare*kg/life,embLo:timeShare*kgLo/Math.max(life,LIFE_LO)/speedFactor,
  embHi:timeShare*kgHi/Math.min(life,LIFE_HI)*speedFactor};
}

if(typeof module!=="undefined"&&module.exports){
 module.exports={GPU_CHIP_PREFIXES,onGpus,gridSpread,pairedProbLower,comparisonLimit,cacheRecompute,providerKey,unsupportedWorkload,powerWarning,loadCouldReverse,loadScenarios,fullServerForecast,estimateServer,SERVER_PROFILES,ENERGY_METHODS,MODELS,PROV,HW,ZI,CLOUD,GR,GR_W,PUE_CLS,PUE_DEF,MODEL_PRICES,MODEL_PRICE_BASIS,MODEL_CAVEATS,PRICES_AS_OF,estimateIT,blendZone,gridBand,meterFootprint,estimateQuality,sizedModel,combineSizeBands,cfeIntensity,contractView,tokenSplit,predDur,combineLogRss,mean,wMean,med};
}
