---
permalink: /
title: ""
excerpt: ""
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

{% if site.google_scholar_stats_use_cdn %}
{% assign gsDataBaseUrl = "https://cdn.jsdelivr.net/gh/" | append: site.repository | append: "@" %}
{% else %}
{% assign gsDataBaseUrl = "https://raw.githubusercontent.com/" | append: site.repository | append: "/" %}
{% endif %}
{% assign url = gsDataBaseUrl | append: "google-scholar-stats/gs_data_shieldsio.json" %}

<span class='anchor' id='about-me'></span>

<div class="profile-intro">
  <div class="profile-intro__brand">
    <span>{{ site.author.employer }}</span>
    <img src="/images/nvidia-logo.svg" width="120" height="22" alt="NVIDIA">
  </div>
  <h1 class="profile-intro__name">{{ site.author.name }} <span lang="zh-Hans">黄炜</span></h1>
  <p class="profile-intro__role">Research Scientist <span>Efficient AI Group</span></p>
  <p class="profile-intro__links">
    <a href="mailto:{{ site.author.email }}">Email</a>
    <a href="{{ site.author.googlescholar | escape }}">Google Scholar</a>
    <a href="https://github.com/{{ site.author.github }}">GitHub</a>
    <a href="https://www.linkedin.com/in/{{ site.author.linkedin }}">LinkedIn</a>
  </p>
  <p>I am a Research Scientist at NVIDIA Research, working with <a href="https://yukangchen.com/">Dr. Yukang Chen</a> and supervised by <a href="https://scholar.google.com/citations?user=E0iCaa4AAAAJ&amp;hl=zh-CN">Prof. Song Han</a>.</p>
  <p>I received my Ph.D. in Electrical and Computer Engineering from the University of Hong Kong (HKU). My doctoral supervisors were <a href="https://xjqi.github.io/">Prof. Xiaojuan Qi</a> and <a href="https://wise.hku.hk/people/">Prof. Shiming Zhang</a>, with <a href="https://zhongruiwang.github.io/">Prof. Zhongrui Wang</a> as my co-supervisor.</p>
  <p>In June 2023, I earned my bachelor's degree in Computer Science. My undergraduate advisor was <a href="https://colalab.net/team/">Prof. Si Liu</a>.</p>
</div>

<div style="background:#f6fbf7; border-left:4px solid #2f855a; border-radius:6px; padding:0.85em 1em; margin:1.1em 0 1.2em; line-height:1.55;">
  <div><strong>Core author:</strong> <span style="color:#d73027"><strong>Long-WAM</strong></span>, <span style="color:#d73027"><strong>Nanolize</strong></span>, <span style="color:#d73027"><strong>Long-RL</strong></span>, <span style="color:#d73027"><strong>LongLive 1.0</strong></span>, <span style="color:#d73027"><strong>LongLive 2.0</strong></span>, <span style="color:#d73027"><strong>Tri-Attention</strong></span>, <span style="color:#d73027"><strong>QeRL</strong></span>, <span style="color:#d73027"><strong>MC#</strong></span>, <span style="color:#d73027"><strong>SliM-LLM</strong></span>, and <span style="color:#d73027"><strong>BiLLM</strong></span>.</div>
  <div style="margin-top:0.35em;"><strong>Industry-scale core contributor:</strong> <a href="https://github.com/NVIDIA-NeMo/Nemotron"><span style="color:#d73027"><strong>Nemotron 3 Nano Omni</strong></span></a>, <a href="https://www.nvidia.com/en-us/ai/cosmos/"><span style="color:#d73027"><strong>Cosmos Simulation</strong></span></a>, and <a href="https://github.com/jd-opensource/JoyAI-Video-Edit"><span style="color:#d73027"><strong>JD JoyAI-Video-Edit</strong></span></a>.</div>
  <div style="margin-top:0.35em;"><i class="fab fa-fw fa-github" aria-hidden="true"></i> Main/core open-source contributions with <strong><span id="github-star-total" title="28,668 GitHub stars">28.7K</span> GitHub stars</strong> in total.</div>
</div>
<script defer src="{{ '/assets/js/github-stars.js' | relative_url }}"></script>

<div class="impact-card">
  <div class="impact-card__text">Our efficient AI work has been integrated into <a href="https://isaac-sim.github.io/IsaacLab/">NVIDIA Isaac Lab</a>, <a href="https://github.com/NVIDIA/TensorRT-LLM">TensorRT-LLM</a>, and <a href="https://sgl-project.github.io/diffusion/index.html">SGLang Diffusion</a>.</div>
  <div class="impact-card__text"><strong>NVIDIA</strong>, Google, Meta, Alibaba, Meituan, Baidu, Tencent, TikTok, Kuaishou, Huawei, Momenta, and JD.</div>
</div>

My research focuses on **Efficient AI**, **Long-context AI**, and **Embodied AI**.


<span class='anchor' id='blogs'></span>

# ✍️ Blogs

<p class="blog-intro">Selected NVIDIA Research blogs co-authored by Wei Huang.</p>

<div class="blog-grid">
  <a class="blog-card" href="https://research.nvidia.com/labs/eai/blogs/pushing-intelligence-to-4-bit/" target="_blank" rel="noopener noreferrer">
    <span class="blog-card__tag">NVIDIA Research Blog</span>
    <h3>Pushing Intelligence to 4-bit</h3>
    <p>NVFP4 across LLM training, inference, KV cache, attention, and real-time long-video generation.</p>
  </a>

  <a class="blog-card" href="https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/" target="_blank" rel="noopener noreferrer">
    <span class="blog-card__tag">NVIDIA Research Blog</span>
    <h3>KV Cache Compression and Its Infra Problems</h3>
    <p>Why production KV compression must work with FlashAttention and paged memory, and how TriAttention closes the gap.</p>
  </a>

  <a class="blog-card" href="https://research.nvidia.com/labs/eai/blogs/scaling-video-training-with-parallelism/" target="_blank" rel="noopener noreferrer">
    <span class="blog-card__tag">NVIDIA Research Blog</span>
    <h3>Scaling Video Training with Parallelism</h3>
    <p>Sequence-parallel systems for long-video understanding, generation, and RL, from MM-SP to Balanced SP.</p>
  </a>

  <a class="blog-card" href="https://research.nvidia.com/labs/eai/blogs/video-gen-is-an-infra-problem/" target="_blank" rel="noopener noreferrer">
    <span class="blog-card__tag">NVIDIA Research Blog</span>
    <h3>Why Video Gen Is an Infra Problem</h3>
    <p>Why long-video generation increasingly depends on efficient training, memory, and deployment infrastructure.</p>
  </a>
</div>




# 💬 Invited Talks and Report

<ul class="talks-list">
  <li class="talks-list__entry talks-list__entry--featured">
    <div class="talks-list__work"><strong>USTC Invited Talk</strong><span>Dec 9, 2026</span></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Talk</span><div>
        <p><strong>Efficient Physical Intelligence in the Agentic Era</strong></p>
        <p>University of Science and Technology of China (USTC), Lab for Data Science</p>
        <p><span class="talks-list__date">3:00-5:00 PM (UTC+8)</span> Online invited talk</p>
      </div></div>
      <div class="talks-list__row"><span class="talks-list__label">Scope</span><div>A synthesis of multiple research works on efficient AI systems, video world models, long-context modeling, and robot learning.</div></div>
    </div>
  </li>
  <li class="talks-list__entry talks-list__entry--featured">
    <div class="talks-list__work"><strong>Long-WAM</strong></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Talks</span><div>
        <p><span class="talks-list__date">Oct 2026</span> <strong>Tsinghua University</strong> (Prof. Mengdi Xu's team) &amp; <strong>Coco Matrix</strong> &middot; <strong>NUS</strong></p>
        <p><span class="talks-list__date">Nov 2026</span> <strong>UC San Diego</strong> &middot; <strong>NVIDIA Autonomous Driving</strong> <span class="talks-list__audience">180+ attendees</span></p>
        <p><strong>Zhejiang University</strong> &middot; <strong>HKU</strong> &middot; <strong>ByteDance</strong> &middot; <a href="https://www.bilibili.com/video/BV1pxsd6FEzp/" title="Long-WAM talk by Wei Huang, October 27, 2026">Qingke Community</a> &middot; Human Five</p>
      </div></div>
      <div class="talks-list__row"><span class="talks-list__label">Media</span><div><a href="https://zhidx.com/p/599560.html" title="Zhidx: Long-WAM gives robots visual memory for real-time control">Zhidx</a> (<a href="https://tech.ifeng.com/c/8x78fi95GWp" title="Phoenix News republication of the Zhidx Long-WAM report">Phoenix News reprint</a>) <span class="talks-list__date">(Oct 2026)</span></div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>Cosmos Simulation</strong><span>Oct-Nov 2026</span></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Official</span><div><a href="https://blogs.nvidia.com/blog/cosmos-open-train-evaluate-deploy-world-models/" title="NVIDIA Cosmos Opens New Tools to Train, Evaluate and Deploy World Models">NVIDIA Blog</a> &middot; <a href="https://developer.nvidia.com/blog/build-world-models-for-interactive-simulation-with-nvidia-cosmos/" title="Build World Models for Interactive Simulation with NVIDIA Cosmos">NVIDIA Technical Blog</a></div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>LayerRecall</strong><span>Sep 2026</span></div>
    <div class="talks-list__details"><div class="talks-list__row"><span class="talks-list__label">Media</span><div><a href="https://m.sohu.com/a/1072322837_473283">AI Era</a></div></div></div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>JoyAI-Video-Edit</strong><span>Jul-Aug 2026</span></div>
    <div class="talks-list__details"><div class="talks-list__row"><span class="talks-list__label">Media</span><div>
      <p><a href="https://www.cnfin.com/kx/detail/20260718/4442481_1.html" title="Xinhua Finance: WAIC launch brief mentioning JoyAI-Video-Edit, July 18, 2026">Xinhua Finance</a> &middot; <a href="https://xinwen.bjd.com.cn/content/s6a73102ae4b03fa51a828842.html" title="Beijing Daily: JD open-sources real-time streaming video editing, August 5, 2026">Beijing Daily</a> &middot; <a href="https://m.bjnews.com.cn/detail/1785919090129311.html" title="The Beijing News: hands-on testing of JoyAI-Video-Edit">The Beijing News</a></p>
      <p><a href="https://36kr.com/newsflashes/3925977640777857" title="36Kr: JD open-sources JoyAI-Video-Edit">36Kr</a> &middot; <a href="https://www.ithome.com/0/978/593.htm" title="IT Home: JD introduces JoyAI-Talker and JoyAI-Video-Edit">IT Home</a></p>
    </div></div></div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>TriAttention</strong></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Talks</span><div>Qingke Community &middot; <a href="https://www.bilibili.com/video/BV1me896CEkR/" title="TriAttention: trigonometric KV-cache compression for long reasoning">Talk by co-author Weian Mao</a> <span class="talks-list__date">(Aug 2026)</span></div></div>
      <div class="talks-list__row"><span class="talks-list__label">Media</span><div><a href="https://finance.sina.cn/stock/jdts/2026-05-14/detail-inhxwenf6779513.d.html">AI Era</a> <span class="talks-list__date">(May 2026)</span></div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>Nemotron 3 Nano Omni</strong><span>Apr 2026</span></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Media</span><div>
        <p><a href="https://tech.huanqiu.com/article/4RMCYEOmz5b" title="Global Times Online's technology coverage of Nemotron 3 Nano Omni, April 29, 2026">Global Times Online (Technology)</a> &middot; <a href="https://www.stcn.com/article/detail/3869511.html" title="Securities Times: NVIDIA releases Nemotron 3 Nano Omni, April 29, 2026">Securities Times</a></p>
        <p><a href="https://siliconangle.com/2026/04/28/nvidia-introduces-nemotron-3-nano-omni-vision-speech-powerful-agentic-ai-use/" title="Nvidia introduces Nemotron 3 Nano Omni with vision and speech for powerful agentic AI use">SiliconANGLE</a> &middot; <a href="https://www.digitimes.com/news/a20260429VL205.html" title="Nvidia launches Nemotron 3 Nano Omni to power unified multimodal AI agents (subscription)">DIGITIMES Asia</a></p>
      </div></div>
      <div class="talks-list__row"><span class="talks-list__label">Official</span><div><a href="https://blogs.nvidia.com/blog/nemotron-3-nano-omni-multimodal-ai-agents/" title="NVIDIA launches Nemotron 3 Nano Omni for multimodal AI agents">NVIDIA Blog</a></div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>QeRL</strong></div>
    <div class="talks-list__details"><div class="talks-list__row"><span class="talks-list__label">Talks</span><div>
      <p><strong>Meituan</strong> &middot; <strong>Huawei</strong></p>
      <p>Qingke Community &middot; <a href="https://qingkeai.online/archives/XoswnRzk">Watch talk</a> <span class="talks-list__date">(Nov 2025)</span></p>
    </div></div></div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>OmniVinci</strong><span>Oct-Nov 2025</span></div>
    <div class="talks-list__details"><div class="talks-list__row"><span class="talks-list__label">Media</span><div><a href="https://www.infoq.com/news/2025/10/nvidia-omnivinci/" title="NVIDIA Introduces OmniVinci, a Research-Only LLM for Cross-Modal Understanding">InfoQ</a> &middot; <a href="https://finance.sina.com.cn/roll/2025-11-06/doc-infwmvkz2048084.shtml">Synced / Sina Finance</a></div></div></div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>LongLive</strong></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Talks</span><div>
        <p><strong>NUS</strong> (Prof. Shuicheng Yan) &middot; <strong>UC San Diego</strong> &middot; <strong>HKU</strong></p>
        <p><strong>ByteDance</strong> &middot; <strong>Tencent</strong></p>
        <p>The Jiangmen (TechBeat) &middot; <a href="https://www.bilibili.com/video/BV1wT2MBCEkn/" title="LongLive at The Jiangmen TechBeat">Talk by co-author Shuai Yang</a> <span class="talks-list__date">(Nov 2025)</span></p>
      </div></div>
      <div class="talks-list__row"><span class="talks-list__label">Media</span><div>
        <p><a href="https://hub.baai.ac.cn/view/49618">AI Era</a> &middot; <a href="https://www.techwalker.com/2025/1020/3172836.shtml" title="TechWalker: real-time interactive long video generation with LongLive, October 20, 2025">TechWalker</a> <span class="talks-list__date">(LongLive 1.0, Oct 2025)</span></p>
        <p><a href="https://www.techwalker.com/2026/0525/3188135.shtml" title="TechWalker: NVIDIA's FP4 video generation system, May 25, 2026">TechWalker</a> <span class="talks-list__date">(LongLive 2.0, May 2026)</span></p>
      </div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>Long-RL</strong></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Talks</span><div><strong>Meituan</strong> &middot; <strong>Momenta</strong> &middot; <strong>Huawei</strong>, among others</div></div>
      <div class="talks-list__row"><span class="talks-list__label">Media</span><div><a href="https://www.jiqizhixin.com/articles/2025-07-14-2">Synced</a> <span class="talks-list__date">(Jul 2025)</span></div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>VideoEspresso</strong><span>Jun 2025</span></div>
    <div class="talks-list__details"><div class="talks-list__row"><span class="talks-list__label">Talks</span><div>AI-Time &middot; <a href="https://www.bilibili.com/video/BV1Yr7Hz1EKi?spm_id_from=333.1387.homepage.video_card.click">Watch talk</a></div></div></div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>BiLLM</strong><span>May-Jun 2024</span></div>
    <div class="talks-list__details">
      <div class="talks-list__row"><span class="talks-list__label">Talks</span><div>AI-Time &middot; <a href="https://www.bilibili.com/video/BV1XM4m1z7RU/?share_source=copy_web&amp;vd_source=c680cccdae8e0fd2e453769e2e789b78">Watch talk</a> <span class="talks-list__date">(May 2024)</span></div></div>
      <div class="talks-list__row"><span class="talks-list__label">Media</span><div>
        <p><a href="https://spectrum.ieee.org/1-bit-llm">IEEE Spectrum</a> <span class="talks-list__date">(May 2024)</span> &middot; Interview by <a href="https://www.newyorker.com/contributors/matthew-hutson">Matthew Hutson</a></p>
        <p><a href="https://www.qbitai.com/2024/06/152191.html" title="QbitAI: BiLLM explained by its authors, June 9, 2024">QbitAI</a> <span class="talks-list__date">(Jun 2024)</span></p>
      </div></div>
    </div>
  </li>
  <li class="talks-list__entry">
    <div class="talks-list__work"><strong>LLaMA3 Quantization</strong><span>Apr 2024</span></div>
    <div class="talks-list__details"><div class="talks-list__row"><span class="talks-list__label">Media</span><div><a href="https://m.thepaper.cn/newsDetail_forward_27189727">QbitAI</a> &middot; <a href="https://arxiv.org/abs/2404.14047" title="An Empirical Study of LLaMA3 Quantization: From LLMs to MLLMs">Paper</a></div></div></div>
  </li>
</ul>
  
# 🔥 News
- *2026.12*: &nbsp;🎉🎉 Five papers have been accepted at **ICLR'27**!
- *2026.11*: &nbsp;🎉🎉 *ReEdit* has been accepted at **AAAI'27**, <span style="color:red">**Oral Paper**</span>!
- *2026.08*: &nbsp;🎉🎉 One paper (*Reinforcing Dual-Path Reasoning in Spatial Vision Language Models*) is accepted by **EMNLP'26**!
- *2026.06*: &nbsp;🎉🎉 One paper (*Anchor Forcing*) is accepted by **ECCV'26**!
- *2026.05*: &nbsp;🎉🎉  Two papers are accepted by **ICML'26**! One for efficent long context compression (*Tri-Attention*) and one for diffusion quantization (*Absorbing Quantization Error*).
- *2026.02*: &nbsp;🎉🎉 One paper for 4D Vision-language Models (*Learning to Reason in 4D: Dynamic Spatial Understanding for Vision Language Models*) is accepted by **CVPR'26**! All the codes are opensourced now!
- *2026.02*: &nbsp;🎉🎉 One paper for extreme MoE-LLMs/VLMs compression (*MC#: Mixture Compressor for Mixture-of-Experts Large Models*) is accepted by **IEEE TPAMI**, <span style="color:red">**Top Journal, IF=20.4**</span>!
- *2026.01*: &nbsp;🎉🎉 Three papers are accepted by **ICLR'26**! One for Low-bit LLM RL (*QeRL*: NVFP4 training for parameter-efficient RL) and two papers (*LongLive*: streaming interactive long-video generation; *OmniVinci*: a foundation model for omni-LLM) for long-video generation and foundation omni-LLMs. All the codes are opensourced now!
- *2025.10*: &nbsp;🎉🎉 One paper for wearable AI guided glucose management (*A Wearable, Dual Closed-loop Insulin Delivery System for Precision Diabetes Management*) is accepted by **Advanced Materials**, <span style="color:red">**Top Interdisciplinary Journal, IF=26.8**</span>!
- *2025.09*: &nbsp;🎉🎉 Two papers are accepted by **Neurips'25**! One for scaling long-video reasoning (*Long-RL*: Scaling RL to Long Videos) and one for unified reasoning model (*Mindomni*: Unleashing reasoning generation in vision language models with rgpo). All the codes are opensourced now!
- *2025.05*: &nbsp;🎉🎉 One paper for structural mixed-precision low-bit quantization for LLMs (*SliM-LLM*) is accepted by **ICML'25**! All the codes are opensourced now!
- *2025.02*: &nbsp;🎉🎉 One paper for efficient fine-grained chain-of-thought video understanding framework (VideoEspresso) is accepted by **CVPR'25**, <span style="color:red">**Oral Paper 0.73%**</span>! All the codes are opensourced now!
- *2025.01*: &nbsp;🎉🎉 Three papers are accepted by **ICLR'25**! One for MoE-LLM compression (*MC-MoE*: MoE-LLM compression) and two papers (*InfoMax*: data pruning; *From-Layers-to-States*: dynamic neural network layer) for data efficiency and dynamic neural networks. All the codes are opensourced now!
- *2024.12*: &nbsp;🎉🎉 One *Technical Report* is accepted by **Visual Intelligence**
- *2024.05*: &nbsp;🎉🎉 One paper for snn security on rram is accepted by **ICCAD'24**! All the codes are opensourced now!
- *2024.04*: &nbsp;🎉🎉 One paper for post-training binary quantization of LLMs is accepted by **ICML'24**! All the codes are opensourced now!

# 📝 Publications

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Technical Report</div><img src='/images/nanolize.jpg' alt="Nanolize condenses the Detectron2 codebase while preserving its behavior" width="100%" style="object-position: center bottom;"></div></div>
<div class='paper-box-text' markdown="1">

[**Nanolize Code with Agents**](https://arxiv.org/abs/2612.10354) <a href="https://github.com/NVlabs/nanolize/stargazers"><img src="https://img.shields.io/github/stars/NVlabs/nanolize.svg?style=social&amp;label=Star" alt="GitHub stars for NVlabs/nanolize" height="20"></a>

Yukang Chen, Weian Mao, Yi Ge, Tianhe Ren, **Wei Huang**, Bohan Zhang, Shuai Yang, Zhengqin Li, Shaoteng Liu, Zeming Li, Haotong Lin, Xihui Liu, Xiaojuan Qi, Song Han

- Coding agents rewrite repositories into smaller implementations while preserving the features users select.
- Rewrites passed all 1,318 behavior checks across 23 open-source repositories.
- Agents used 36.5% fewer tokens to understand the rewritten Detectron2 codebase.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2612.10354"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/nanolize"> <strong>Code</strong></a>
    <a href="https://nvlabs.github.io/nanolize/"> <strong>Project</strong></a>
    <a href="https://youtu.be/xcmsp6PqqwI"> <strong>Video</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()"><strong>Abstract</strong></a>
    <div class="abstract" style="overflow: hidden; display: none;">
        <p>Large codebases cost agents tokens every time they read or modify them. Nanolize separates rewriting from verification: one agent builds a compact implementation from a specification, while another prepares tests against the original code. A verifier checks the rewrite against those fixed tests. Measured in tokens, code size fell by 45.3% on average across nine repositories and by 58.8% across another fourteen spanning seven languages.</p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Technical Report</div><img src='https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/assets/backdrop.jpg?v=20261026' alt="Interactive World Simulation with Cosmos for Physical AI" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**Interactive World Simulation with Cosmos for Physical AI**](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf) <img src='https://img.shields.io/github/stars/NVIDIA/Cosmos.svg?style=social&label=Star' alt="GitHub stars for NVIDIA Cosmos" height="20">

**NVIDIA Team** (**Wei Huang** is a contributor)

- A shared framework that adapts Cosmos world foundation models into real-time, streaming interactive simulators for Physical AI.
- Supports action-conditioned camera navigation and robot manipulation, controllable video transfer, and synchronized multi-view autonomous-driving simulation.
- Releases open-source code and open-weight Cosmos3-Nano-Sim models for bimanual manipulation, spatial control, and autonomous driving.

<div style="display: inline">
    <a href="https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf"> <strong>Paper</strong></a>
    <a href="https://github.com/NVIDIA/cosmos"> <strong>Code</strong></a>
    <a href="https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/"> <strong>Project</strong></a>
    <a href="https://huggingface.co/collections/nvidia/cosmos3-examples"> <strong>Models</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract" style="overflow: hidden; display: none;">
        <p> This technical report presents a unified framework for adapting Cosmos world foundation models to real-time interactive world simulation. By streaming visual observations in response to actions and scene controls, the framework supports evolving virtual environments for embodied agents across robot manipulation, camera navigation, controllable video transfer, and multi-view autonomous-driving simulation. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Under Review</div><img src='https://img.youtube.com/vi/sQGoMf6au1Y/maxresdefault.jpg' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**Long-WAM: Scaling the Context of World-Action Models**](https://arxiv.org/abs/2610.10528) <a href="https://github.com/NVlabs/LongLive/stargazers"><img src="https://img.shields.io/github/stars/NVlabs/LongLive.svg?style=social&amp;label=Star" alt="GitHub stars for NVlabs/LongLive" height="20"></a>

**Wei Huang\***, Bohan Zhang\*, Chenzhi Liu, Isabella Liu, Shuai Yang, Weian Mao, Luozhou Wang, Yicheng Xiao, Weifeng Lin, Qixin Hu, Bryan Chu, Sifei Liu, Jim (Linxi) Fan, Xiaojuan Qi, Song Han, Yukang Chen

- Long-context world-action modeling with streaming visual memory for real-time robot control.
- Autoregressive video pretraining and context scaling improve long-horizon manipulation across simulation and real robots.
- Streaming observation encoding, asynchronous execution, and hardware acceleration enable real-time deployment on RTX 5090, DGX Spark, and Jetson AGX Thor.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2610.10528"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/LongLive/tree/main/Long-WAM"> <strong>Code</strong></a>
    <a href="https://nvlabs.github.io/LongLive/Long-WAM/"> <strong>Project</strong></a>
    <a href="https://www.youtube.com/watch?v=sQGoMf6au1Y"> <strong>Video</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">
        <p> We present Long-WAM, a model-system framework for scaling the context of causal world-action models under real-time control constraints. Long-WAM learns causal prediction from robot and egocentric videos without action labels, then preserves this history-to-future structure during world-action adaptation. Longer visual histories improve control when paired with autoregressive video pretraining, while streaming observation encoding, asynchronous execution, and hardware-specific acceleration enable real-time deployment on RTX 5090, DGX Spark, Jetson AGX Thor, Unitree G1, and YAM. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Technical Report</div><img src='https://raw.githubusercontent.com/jd-opensource/JoyAI-Video-Edit/main/assets/teaser.jpg' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**JoyAI-Video-Edit: Real-Time Open-Ended Video Editing with Autoregressive Diffusion**](https://arxiv.org/abs/2608.03974) <img src='https://img.shields.io/github/stars/jd-opensource/JoyAI-Video-Edit.svg?style=social&label=Star' alt="sym" height="100%">

Yicheng Xiao, Wenxun Dai, Xinran Qin, Lin Song, Maoquan Zhang, Hang Xu, Yukang Chen, Yitong Li, Guohui Zhang, Yuan Zhang, Xuying Zhang, Tommy Zhang, Jianlong Yuan, Peihao Li, Shuai Lu, Siming Fu, Chuyang Zhao, Xin Han, Jie Huang, Wenbo Li, Guoqing Ma, **Wei Huang**, Xiaojuan Qi, Haoyang Huang, Nan Duan

- Real-time, instruction-guided video editing for open-ended video streams.
- 16B-parameter autoregressive diffusion framework with chunk-wise causal generation and bounded compute.
- End-to-end 720p video editing at approximately 30 FPS on a single NVIDIA B200 GPU.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2608.03974"> <strong>Paper</strong></a>
    <a href="https://github.com/jd-opensource/JoyAI-Video-Edit"> <strong>Code</strong></a>
    <a href="https://huggingface.co/jdopensource/JoyAI-Video-Edit"> <strong>Model</strong></a>
    <a href="https://joyai-labs.jd.com/v2v/"> <strong>Demo</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">
        <p> We present JoyAI-Video-Edit, a 16B-parameter autoregressive diffusion framework for real-time, open-ended video editing. The system edits frames causally without access to future frames or a predefined duration, combining chunk-wise autoregressive adaptation, Source-Anchored Distribution Matching Distillation, and Long-Horizon Autoregressive Distillation to reduce train-inference mismatch, preserve source fidelity, and mitigate temporal drift. It achieves end-to-end 720p video editing at approximately 30 FPS on a single NVIDIA B200 GPU. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Under Review</div><img src='https://raw.githubusercontent.com/NVlabs/LongLive/main/LongLive2.0/assets/longlive2/teaser.jpg' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**LongLive-2.0: An NVFP4 Parallel Infrastructure for Long Video Generation**](https://arxiv.org/abs/2605.18739) <a href="https://github.com/NVlabs/LongLive/stargazers"><img src="https://img.shields.io/github/stars/NVlabs/LongLive.svg?style=social&amp;label=Star" alt="GitHub stars for NVlabs/LongLive" height="20"></a>

Yukang Chen\*, Luozhou Wang\*, **Wei Huang\***, Shuai Yang\*, Bohan Zhang, Yicheng Xiao, Ruihang Chu, Weian Mao, Qixin Hu, Shaoteng Liu, Yuyang Zhao, Huizi Mao, Ying-Cong Chen, Enze Xie, Xiaojuan Qi, Song Han

- End-to-end NVFP4 parallel infrastructure for long-video generation training and inference.
- Balanced sequence parallel AR training with NVFP4 reduces memory cost and accelerates long-video training.
- W4A4 inference, NVFP4 KV cache, parallel dequantization, and asynchronous VAE decoding enable efficient long-video generation.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2605.18739"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/LongLive"> <strong>Code</strong></a>
    <a href="https://nvlabs.github.io/LongLive/LongLive2/"> <strong>Project</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">
        <p> We present LongLive-2.0, an NVFP4-based parallel infrastructure for the full training and inference workflow of long video generation. For training, LongLive-2.0 introduces Balanced SP for sequence-parallel autoregressive training and combines it with NVFP4 precision to reduce memory cost and accelerate computation. For inference, LongLive-2.0 enables W4A4 NVFP4 execution, NVFP4 KV cache, parallel dequantization, and asynchronous streaming VAE decoding to improve end-to-end throughput. Experiments show up to 2.15x training speedup and 1.84x inference speedup, with LongLive-2.0-5B reaching 45.7 FPS while maintaining strong benchmark performance. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Technical Report</div><img src='https://raw.githubusercontent.com/NVIDIA-NeMo/Nemotron/main/docs/assets/omni-3.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence**](https://arxiv.org/abs/2604.24954) <img src='https://img.shields.io/github/stars/NVIDIA-NeMo/Nemotron.svg?style=social&label=Star' alt="sym" height="100%">

NVIDIA, including **Wei Huang**, et al.

- 30B-A3B hybrid Mamba-Transformer MoE for efficient multimodal intelligence.
- Native support for text, image, video, and audio in a unified model.
- Open model checkpoints, training recipes, datasets, and codebase for research and development.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2604.24954"> <strong>Paper</strong></a>
    <a href="https://github.com/NVIDIA-NeMo/Nemotron"> <strong>Code</strong></a>
    <a href="https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"> <strong>Model</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">
        <p> We introduce Nemotron 3 Nano Omni, an efficient open multimodal model with native support for text, image, video, and audio. Built on the Nemotron 3 Nano 30B-A3B backbone, the model incorporates multimodal token-reduction techniques for lower inference latency and higher throughput while improving document understanding, long audio-video comprehension, and agentic computer use. The release includes model checkpoints, training recipes, portions of training data, and code to support further research and development. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICML 2026</div><img src='https://raw.githubusercontent.com/WeianMao/triattention/main/docs/assets/motivation.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**TriAttention: Efficient Long Reasoning with Trigonometric KV Compression**](https://arxiv.org/pdf/2604.04921) <img src='https://img.shields.io/github/stars/WeianMao/triattention.svg?style=social&label=Star' alt="sym" height="100%">

Weian Mao\*, Xi Lin\*, **Wei Huang\***, Yuxin Xie, Tianfu Fu, Bohan Zhuang, Song Han, Yukang Chen

- 2.5x throughput on AIME25 long reasoning while matching Full Attention accuracy (40.8 vs 40.8)
- 10.7x KV memory reduction with trigonometric frequency-domain compression
- OpenClaw compatible — enables local deployment on 24GB RTX 4090

<div style="display: inline">
    <a href="https://arxiv.org/pdf/2604.04921"> <strong>Paper</strong></a>
    <a href="https://github.com/WeianMao/triattention"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Extended reasoning in large language models (LLMs) creates severe KV cache memory bottlenecks. Leading KV cache compression methods estimate KV importance using attention scores from recent post-RoPE queries. However, queries rotate with position during RoPE, making representative queries very few, leading to poor top-key selection and unstable reasoning. To avoid this issue, we turn to the pre-RoPE space, where we observe that Q and K vectors are highly concentrated around fixed non-zero centers and remain stable across positions -- Q/K concentration. We show that this concentration causes queries to preferentially attend to keys at specific distances (e.g., nearest keys), with the centers determining which distances are preferred via a trigonometric series. Based on this, we propose TriAttention to estimate key importance by leveraging these centers. Via the trigonometric series, we use the distance preference characterized by these centers to score keys according to their positions, and also leverage Q/K norms as an additional signal for importance estimation. On AIME25 with 32K-token generation, TriAttention matches Full Attention reasoning accuracy while achieving 2.5x higher throughput or 10.7x KV memory reduction, whereas leading baselines achieve only about half the accuracy at the same efficiency. TriAttention enables OpenClaw deployment on a single consumer GPU, where long context would otherwise cause out-of-memory with Full Attention. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">IEEE TPAMI<span style="color:red">Journal IF=20.4</span></div><img src='/images/MC_SHARP.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**MC#: Mixture Compressor for Mixture-of-Experts Large Models**](https://arxiv.org/abs/2510.10962) <img src='https://img.shields.io/github/stars/Aaronhuang-778/MC-MoE.svg?style=social&label=Star' alt="sym" height="100%">

**Wei Huang**, Yue Liao, Yukang Chen, Jianhui Liu, Si Liu, Shiming Zhang, Shuicheng Yan, Xiaojuan Qi

- Accurate weight-only quantization (Weight=1.5～2.5bit) for both MoE-LLMs and MoE-VLMs
- Online Top-any Pruning (OTP) uses Gumbel-Softmax sampling to dynamically select a subset of experts per token
- On DeepSeek-VL2, MC# achieves a 6.2 times weight reduction at 2.57 average bits with only a 1.7% accuracy drop across five multimodal benchmarks. Additionally, OTP reduces expert activation over 20% with less than 1% performance degradation, demonstrating strong potential for efficient MoE-based model deployment.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2510.10962"> <strong>Paper</strong></a>
    <a href="https://github.com/Aaronhuang-778/MC-MoE"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Mixture-of-Experts (MoE) effectively scales large language models (LLMs) and vision-language models (VLMs) by increasing capacity through sparse activation. However, preloading all experts into memory and activating multiple experts per input introduces significant computational and memory overhead, making the expert module a major contributor to model size and inference cost. To address this, we propose MC# (Mixture-Compressor-sharp), a framework that combines static quantization and dynamic expert pruning by leveraging the significance of experts and tokens for aggressive compression of MoE-LLMs/VLMs. To reduce storage and loading costs, we introduce Pre-Loading Mixed-Precision Quantization (PMQ), which optimizes bit allocation via linear programming, balancing expert importance and quantization error for a Pareto-optimal trade-off between size and performance. To reduce runtime computation, Online Top-any Pruning (OTP) uses Gumbel-Softmax sampling to dynamically select a subset of experts per token, enabling fine-grained control over activation. By combining PMQ's static bit-width optimization with OTP's dynamic routing, MC# achieves extreme compression with minimal accuracy loss. On DeepSeek-VL2, MC# achieves a 6.2 times weight reduction at 2.57 average bits with only a 1.7% accuracy drop across five multimodal benchmarks. Additionally, OTP reduces expert activation over 20% with less than 1% performance degradation, demonstrating strong potential for efficient MoE-based model deployment. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICLR 2026</div><img src='https://raw.githubusercontent.com/NVlabs/QeRL/main/assets/qerl.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**QeRL: Beyond Efficiency -- Quantization-enhanced Reinforcement Learning for LLMs**](https://arxiv.org/pdf/2510.11696v1) <img src='https://img.shields.io/github/stars/NVlabs/QeRL.svg?style=social&label=Star' alt="sym" height="100%">

**Wei Huang**, Yi Ge, Shuai Yang, Yicheng Xiao, Huizi Mao, Yujun Lin, Hanrong Ye, Sifei Liu, Ka Chun Cheung, Hongxu Yin, Yao Lu, Xiaojuan Qi, Song Han, Yukang Chen

- 🧠 4-bit quantized RL training.
- 💪 Train a 32B LLM on a single H100 GPU.
- 🎯 Accuracy on par with bfloat16-level accuracy.
- 🔥 Supports NVFP4 quantization format.

<div style="display: inline">
    <a href="https://arxiv.org/pdf/2510.11696v1"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/QeRL"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> We propose QeRL, a Quantization-enhanced Reinforcement Learning framework for large language models (LLMs). While RL is essential for LLMs' reasoning capabilities, it is resource-intensive, requiring substantial GPU memory and long rollout durations. QeRL addresses these issues by combining NVFP4 quantization with Low-Rank Adaptation (LoRA), accelerating rollout phase of RL while reducing memory overhead. Beyond efficiency, our findings show that quantization noise increases policy entropy, enhancing exploration, and enabling the discovery of better strategies during RL. To further optimize exploration, QeRL introduces an Adaptive Quantization Noise (AQN) mechanism, which dynamically adjusts noise during training. Experiments demonstrate that QeRL delivers over 1.5 times speedup in the rollout phase. Moreover, this is the first framework to enable RL training of a 32B LLM on a single H100 80GB GPU, while delivering overall speedups for RL training. It also achieves faster reward growth and higher final accuracy than 16-bit LoRA and QLoRA, while matching the performance of full-parameter fine-tuning on mathematical benchmarks such as GSM8K (90.8%) and MATH 500 (77.4%) in the 7B model. These results establish QeRL as an efficient and effective framework for RL training in LLMs. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICLR 2026</div><img src='https://raw.githubusercontent.com/NVlabs/LongLive/main/LongLive2.0/assets/longlive2/LongLive1_teaser.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**LongLive: Real-time Interactive Long Video Generation**](https://arxiv.org/abs/2509.22622) <a href="https://github.com/NVlabs/LongLive/stargazers"><img src="https://img.shields.io/github/stars/NVlabs/LongLive.svg?style=social&amp;label=Star" alt="GitHub stars for NVlabs/LongLive" height="20"></a>

Shuai Yang, **Wei Huang**, Ruihang Chu, Yicheng Xiao, Yuyang Zhao, Xianbang Wang, Muyang Li, Enze Xie, Yingcong Chen, Yao Lu, Song Han, Yukang Chen

- Generates video in real time as users enter text prompts.
- 20.7 FPS on a single H100, up to 240s per clip. Fine-tunes SOTA short-video models (e.g., Wan) into long-video generators.
- One step closer to World Models.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2509.22622"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/LongLive"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> We present LongLive, a frame-level autoregressive (AR) framework for real-time and interactive long video generation. Long video generation presents challenges in both efficiency and quality. Diffusion and Diffusion-Forcing models can produce high-quality videos but suffer from low efficiency due to bidirectional attention. Causal attention AR models support KV caching for faster inference, but often degrade in quality on long videos due to memory challenges during long-video training. In addition, beyond static prompt-based generation, interactive capabilities, such as streaming prompt inputs, are critical for dynamic content creation, enabling users to guide narratives in real time. This interactive requirement significantly increases complexity, especially in ensuring visual consistency and semantic coherence during prompt transitions. To address these challenges, LongLive adopts a causal, frame-level AR design that integrates a KV-recache mechanism that refreshes cached states with new prompts for smooth, adherent switches; streaming long tuning to enable long video training and to align training and inference (train-long-test-long); and short window attention paired with a frame-level attention sink, shorten as frame sink, preserving long-range consistency while enabling faster generation. With these key designs, LongLive fine-tunes a 1.3B-parameter short-clip model to minute-long generation in just 32 GPU-days. At inference, LongLive sustains 20.7 FPS on a single NVIDIA H100, achieves strong performance on VBench in both short and long videos. LongLive supports up to 240-second videos on a single H100 GPU. LongLive further supports INT8-quantized inference with only marginal quality loss. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICLR 2026</div><img src='https://raw.githubusercontent.com/NVlabs/OmniVinci/main/assets/arch.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**OmniVinci: Enhancing Architecture and Data for Omni-Modal Understanding LLM**](https://arxiv.org/abs/2510.15870) <img src='https://img.shields.io/github/stars/NVlabs/OmniVinci.svg?style=social&label=Star' alt="sym" height="100%">

Hanrong Ye\*, Chao-Han Huck Yang\*, Arushi Goel\*,**Wei Huang\***, Ligeng Zhu\*, Yuanhang Su\*, Sean Lin\*, An-Chieh Cheng\*, Zhen Wan\*, Jinchuan Tian\*, Yuming Lou\*, Dong Yang\*, Zhijian Liu, Yukang Chen, Ambrish Dantrey, Ehsan Jahangiri, Sreyan Ghosh, Daguang Xu, Ehsan Hosseini Asl, Danial Mohseni Taheri, Vidya Murali, Sifei Liu, Yao Lu, Oluwatobi Olabiyi, Yu-Chiang Frank Wang, Rafael Valle, Bryan Catanzaro, Andrew Tao, Song Han, Jan Kautz, Hongxu Yin\*, Pavlo Molchanov\*

- OmniAlignNet for strengthening alignment between vision and audio embeddings in a shared omni-modal latent space.
- emporal Embedding Grouping for capturing relative temporal alignment between vision and audio signals.
- Constrained Rotary Time Embedding for encoding absolute temporal information in omni-modal embeddings. We introduce a curation and synthesis pipeline that generates 24M single-modal and omni-modal conversations.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2510.15870"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/OmniVinci"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Advancing machine intelligence requires developing the ability to perceive across multiple modalities, much as humans sense the world. We introduce OmniVinci, an initiative to build a strong, open-source, omni-modal LLM. We carefully study the design choices across model architecture and data curation. For model architecture, we present three key innovations: (i) OmniAlignNet for strengthening alignment between vision and audio embeddings in a shared omni-modal latent space; (ii) Temporal Embedding Grouping for capturing relative temporal alignment between vision and audio signals; and (iii) Constrained Rotary Time Embedding for encoding absolute temporal information in omni-modal embeddings. We introduce a curation and synthesis pipeline that generates 24M single-modal and omni-modal conversations. We find that modalities reinforce one another in both perception and reasoning. Our model outperforms Qwen2.5-Omni with +19.05 on DailyOmni (cross-modal understanding), +1.7 on MMAR (audio), and +3.9 on Video-MME (vision), while using just 0.2T training tokens - a 6 times reduction compared to Qwen2.5-Omni’s 1.2T. We finally demonstrate omni-modal advantages in downstream applications spanning robotics, medical AI, and smart factory. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Advanced Materials<span style="color:red">Journal IF=26.8</span></div><img src='/images/dual_loop.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**A Wearable, Dual Closed-loop Insulin Delivery System for Precision Diabetes Management**](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adma.202514945)

**Xuecheng He\***, **Wei Huang\***, Wensheng Lin, Binbin Cui, Xinyu Tian, Jing Bai, Dingyao Liu, Ivo Pang, Hao Huang, Shixian Lin, Jixiang Zhu, Jinqiang Wang, Shiming Zhang

- We have presented a wearable DuoLoop insulin delivery system to address the safety issues associated with traditional single closed-loop ones.
- The 1st closed-loop system automates insulin delivery through wearable CGMs. The 2nd closed-loop system involves the GRI, where the insulin release rate depends on real-time in vivo glucose levels. 
- To link the two sections, an AI algorithm was developed by training on extensive glucose data sets, which enables accurate predictions and guides GRI delivery at optimal dosage and timing.

<div style="display: inline">
    <a href="[https://arxiv.org/abs/2507.07966](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adma.202514945)"> <strong>Paper</strong></a>
    <a href=""> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Effective blood glucose management is an increasing demand worldwide. Traditional solutions separate glucose detection and insulin delivery, which is less efficient compared to emerging closed-loop wearable systems controlled by continuous glucose monitors (CGMs). However, CGM-controlled systems raise new safety risks, as false CGMs readings can cause insulin overdose, which results in hypoglycemia and fatal consequences. This work proposes a concept of a dual closed-loop insulin delivery system (DuoLoop) to mitigate the risk issue of CGM-controlled systems. The first closed-loop is automated insulin delivery controlled by CGM. The second closed-loop is the controlled release of glucose-responsive insulin (GRI), whose release rate depends on actual glucose levels. A customized algorithm is trained and embedded into the wearable CGMs for edge computing. The DuoLoop system shows improved safety in preliminary in vivo test (longer normoglycemia durations, 98.82% vs 92.10%), encouraging its deployment toward precision diabetes care. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Neurips 2025</div><img src='/images/longRL.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**Scaling RL to Long Videos**](https://arxiv.org/abs/2507.07966) <img src='https://img.shields.io/github/stars/NVlabs/Long-RL.svg?style=social&label=Star' alt="sym" height="100%">

**Yukang Chen\***, **Wei Huang\***, Baifeng Shi, Qinghao Hu, Hanrong Ye, Ligeng Zhu, Zhijian Liu, Pavlo Molchanov, Jan Kautz, Xiaojuan Qi, Sifei Liu, Hongxu Yin, Yao Lu, Song Han

- MR-SP infrastructure with sequence parallelism and vLLM-based cached-embedding rollouts, enabling up to 8,192 frames, hour-long RL on 8×A100, 2.1× speedup, and strong results (VideoMME 65.1% no subs, 71.1% with subs) via LongVILA-R1-7B.
- Two-stage pipeline combining CoT-SFT and RL to scale reasoning for long-horizon video understanding.
- LongVideo-Reason (104K long-video QA pairs) with high-quality chain-of-thought annotations across diverse domains.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2507.07966"> <strong>Paper</strong></a>
    <a href="https://github.com/NVlabs/Long-RL"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> We introduce a full-stack framework that scales up reasoning in vision-language models (VLMs) to long videos, leveraging reinforcement learning. We address the unique challenges of long video reasoning by integrating three critical components: (1) a large-scale dataset, LongVideo-Reason, comprising 104K long video QA pairs with high-quality reasoning annotations across diverse domains such as sports, games, and vlogs; (2) a two-stage training pipeline that extends VLMs with chain-of-thought supervised fine-tuning (CoT-SFT) and reinforcement learning (RL); and (3) a training infrastructure for long video RL, named Multi-modal Reinforcement Sequence Parallelism (MR-SP), which incorporates sequence parallelism and a vLLM-based engine tailored for long video, using cached video embeddings for efficient rollout and prefilling. In our experiments, LongVILA-R1-7B achieves strong performance on video benchmarks, reaching 65.1% and 71.1% accuracy on VideoMME without and with subtitles, respectively, and consistently outperforming LongVILA-7B across multiple benchmarks. Moreover, LongVILA-R1-7B supports processing up to 8,192 video frames per video, and configurable FPS settings. Notably, our MR-SP system achieves up to 2.1x speedup on long video RL training. In addition, we release our training system for public availability that supports RL training on various modalities (video, text, and audio), various models (VILA and Qwen series), and even image and video generation models. On a single A100 node (8 GPUs), it supports RL training on hour-long videos (e.g., 3,600 frames). </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICML 2025</div><img src='https://raw.githubusercontent.com/Aaronhuang-778/SliM-LLM/main/imgs/WX20240527-155305%402x.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models**](https://arxiv.org/abs/2405.14917) <img src='https://img.shields.io/github/stars/Aaronhuang-778/SliM-LLM.svg?style=social&label=Star' alt="sym" height="100%">

**Wei Huang**, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang, Xiaojuan Qi

- A novel scheme that observes and proves the structure-clustering of salient elements in LLMs weight matrix.
- The first group-wise mixed-precision quantization framework for LLMs.
- Serve as a plug-and-play approach to GPTQ/Omniquant/..., improving the inference-friendly method under low-bit quantization.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2405.14917"> <strong>Paper</strong></a>
    <a href="https://github.com/Aaronhuang-778/SliM-LLM"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Large language models (LLMs) achieve remarkable performance in natural language understanding but require substantial computation and memory resources. Post-training quantization (PTQ) is a powerful compression technique extensively investigated in LLMs. However, existing PTQ methods are still not ideal in terms of accuracy and efficiency, especially with below 4 bit-widths. Standard PTQ methods using group-wise quantization suffer difficulties in quantizing LLMs accurately to such low-bit, but advanced methods remaining high-precision weights element-wisely are hard to realize their theoretical hardware efficiency. This paper presents a Salience-Driven Mixed-Precision Quantization scheme for LLMs, namely SliM-LLM. The scheme exploits the salience distribution of weights to determine optimal bit-width and quantizers for accurate LLM quantization, while aligning bit-width partition to groups for compact memory usage and fast integer inference. Specifically, the proposed SliM-LLM mainly relies on two novel techniques: (1) Salience-Determined Bit Allocation utilizes the clustering characteristics of salience distribution to allocate the bit-widths of each group, increasing the accuracy of quantized LLMs and maintaining the inference efficiency; (2) Salience-Weighted Quantizer Calibration optimizes the parameters of the quantizer by considering the element-wise salience within the group, balancing the maintenance of salient information and minimization of errors. Comprehensive experiments show that SliM-LLM significantly improves the accuracy of LLMs at ultra-low bits, e.g., 2-bit LLaMA-7B achieves a 5.5-times memory-saving than original model on NVIDIA A800 GPUs, and 48% decrease of perplexity compared to the state-of-the-art gradient-free PTQ method. Moreover, SliM-LLM+, which is integrated from the extension of SliM-LLM with gradient-based quantizers, further reduces perplexity by 35.1%. </p>
    </div>
</div>

</div>
</div>


<div class='paper-box'><div class='paper-box-image'><div><div class="badge">CVPR 2025 <span style="color:red">Oral</span></div><img src='/images/videoexpresso.jpeg' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**VideoEspresso: A Large-Scale Chain-of-Thought Dataset for Fine-Grained Video Reasoning via Core Frame Selection**](https://arxiv.org/pdf/2411.14794) <img src='https://img.shields.io/github/stars/hshjerry/VideoEspresso.svg?style=social&label=Star' alt="sym" height="100%">

Songhao Han, **Wei Huang**, Hairong Shi, Le Zhuo, Xiu Su, Shifeng Zhang, Xu Zhou, Xiaojuan Qi, Yue Liao, Si Liu

- A novel dataset designed to enhance video reasoning by addressing the limitations of existing datasets in terms of scale and granularity.
- We proposed a  Hybrid LVLMs Collaboration framework achieving cost-effective and accurate video reasoning, outperforming baseline models on the majority of tasks across our proposed benchmark.
- VideoEspresso sets a new starting point in video reasoning, offering rich annotations that facilitate advanced multimodal understanding.

<div style="display: inline">
    <a href="https://arxiv.org/pdf/2411.14794"> <strong>Paper</strong></a>
    <a href="https://github.com/hshjerry/VideoEspresso"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
    </div>
</div>

</div>
</div>


<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICLR 2025</div><img src='https://raw.githubusercontent.com/Aaronhuang-778/MC-MoE/main/imgs/WX20241009-191322%402x.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**MC-MoE: Mixture Compressor for Mixture-of-Experts LLMs Gains More**](https://arxiv.org/abs/2410.06270) <img src='https://img.shields.io/github/stars/Aaronhuang-778/MC-MoE.svg?style=social&label=Star' alt="sym" height="100%">

**Wei Huang**, Yue Liao, Jianhui Liu, Ruifei He, Haoru Tan, Shiming Zhang, Hongsheng Li, Si Liu, Xiaojuan Qi

- MC-MoE for accurate weight-only quantization (Weight=1.5～2.5bit).
- MC-MoE for efficient online dynamic pruning (additional compression ratio > 10%)
- MC-MoE integrates static quantization and dynamic pruning to collaboratively achieve extreme compression for MoE-LLMs with less accuracy loss, ensuring an optimal trade-off between performance and efficiency.
- For instance, at 2.54 bits, MC-MoE compresses 76.6% of the model, with only a 3.8% average accuracy loss. During dynamic inference, we further reduce activated parameters by 15%, with a performance drop of less than 0.6%.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2410.06270"> <strong>Paper</strong></a>
    <a href="https://github.com/Aaronhuang-778/MC-MoE"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Mixture-of-Experts large language models (MoE-LLMs) marks a significant step forward of language models, however, they encounter two critical challenges in practice: 1) expert parameters lead to considerable memory consumption and loading latency; and 2) the current activated experts are redundant, as many tokens may only require a single expert. Motivated by these issues, we investigate the MoE-LLMs and make two key observations: a) different experts exhibit varying behaviors on activation reconstruction error, routing scores, and activated frequencies, highlighting their differing importance, and b) not all tokens are equally important -- only a small subset is critical. Building on these insights, we propose MC-MoE, a training-free Mixture-Compressor for MoE-LLMs, which leverages the significance of both experts and tokens to achieve an extreme compression. First, to mitigate storage and loading overheads, we introduce Pre-Loading Mixed-Precision Quantization, which formulates the adaptive bit-width allocation as a Linear Programming problem, where the objective function balances multi-factors reflecting the importance of each expert. Additionally, we develop Online Dynamic Pruning, which identifies important tokens to retain and dynamically select activated experts for other tokens during inference to optimize efficiency while maintaining performance. Our MC-MoE integrates static quantization and dynamic pruning to collaboratively achieve extreme compression for MoE-LLMs with less accuracy loss, ensuring an optimal trade-off between performance and efficiency. Extensive experiments confirm the effectiveness of our approach. For instance, at 2.54 bits, MC-MoE compresses 76.6% of the model, with only a 3.8% average accuracy loss. During dynamic inference, we further reduce activated parameters by 15%, with a performance drop of less than 0.6%. </p>
    </div>
</div>

</div>
</div>



<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Visual Intelligence</div><img src='https://raw.githubusercontent.com/Macaronlin/LLaMA3-Quantization/master/images/overview.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**An Empirical Study of LLaMA3 Quantization: From LLMs to MLLMs**](https://link.springer.com/article/10.1007/s44267-024-00070-x) <img src='https://img.shields.io/github/stars/Macaronlin/LLaMA3-Quantization.svg?style=social&label=Star' alt="sym" height="100%">

**Wei Huang**, Xingyu Zheng, Xudong Ma, Haotong Qin, Chengtao Lv, Hong Chen, Jie Luo, Xiaojuan Qi, Xianglong Liu, Michele Magno

- Explore the performance of LLaMA3 series models under existing post-training quantization and LoRA-finetuning methods.
- Point out the significant performance loss of MLLMs based on LLaMA3 under low-bit post-training quantization.
- Highlights the significant performance gap under low bit-width that needs to be bridged in future developments.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2404.14047"> <strong>Paper</strong></a>
    <a href="https://github.com/Macaronlin/LLaMA3-Quantization"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> The LLaMA family has become one of the most powerful open-source Large Language Models (LLMs) and the popular LLM backbones of Multimodal Large Language Models (MLLMs), widely applied in Computer Vision (CV) and Natural Language Understanding (NLU) tasks. Notably, LLaMA3 models have recently been released and achieve impressive performance across various with super-large scale pre-training on over 15T tokens of data. Given the wide application of low-bit quantization for LLMs in resource-limited scenarios, we explore LLaMA3's capabilities when quantized to low bit-width. This exploration can potentially unveil new insights and challenges for low-bit quantization of LLaMA3 and other forthcoming LLMs, especially in addressing performance degradation problems that suffer in LLM compression. Specifically, we comprehensively evaluate the 10 existing post-training quantization and LoRA-finetuning methods of LLaMA3 on 1-8 bits and diverse datasets to reveal LLaMA3's low-bit quantization performance. To uncover the capabilities of low-bit quantized MLLM, we assessed the performance of the LLaMA3-based LLaVA-Next-8B model under 2-4 ultra-low bits with post-training quantization methods. Our experimental results indicate that LLaMA3 still suffers non-negligent degradation in linguistic and visual contexts, particularly under ultra-low bit widths. This highlights the significant performance gap under low bit-width that needs to be bridged in future developments. We expect that this empirical study will prove valuable in advancing future models, driving LLMs and MLLMs to achieve higher accuracy at lower bit to enhance practicality. </p>
    </div>
</div>

</div>
</div>


<div class='paper-box'><div class='paper-box-image'><div><div class="badge">ICML 2024</div><img src='https://raw.githubusercontent.com/Aaronhuang-778/BiLLM/main/imgs/main.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**BiLLM: Pushing the Limit of Post-Training Quantization for LLMs**](https://arxiv.org/abs/2402.04291) <img src='https://img.shields.io/github/stars/Aaronhuang-778/BiLLM.svg?style=social&label=Star' alt="sym" height="100%">

**Wei Huang**, Yangdong Liu, Haotong Qin, Ying Li, Shiming Zhang, Xianglong Liu, Michele Magno, Xiaojuan Qi

- Compress LLM weights to as low as 1.08-1.1 bit and exceeds the performance of previous quantization methods at 2-bit or even 3-bit.
- Implements high-performance binary LLM in PTQ mode, efficiently achieving 1bit LLM compression without additional training and backpropagation.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2402.04291"> <strong>Paper</strong></a>
    <a href="https://github.com/Aaronhuang-778/BiLLM"> <strong>Code</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Pretrained large language models (LLMs) exhibit exceptional general language processing capabilities but come with significant demands on memory and computational resources. As a powerful compression technology, binarization can extremely reduce model weights to a mere 1 bit, lowering the expensive computation and memory requirements. However, existing quantization techniques fall short of maintaining LLM performance under ultra-low bit-widths. In response to this challenge, we present BiLLM, a groundbreaking 1-bit post-training quantization scheme tailored for pretrained LLMs. Based on the weight distribution of LLMs, BiLLM first identifies and structurally selects salient weights, and minimizes the compression loss through an effective binary residual approximation strategy. Moreover, considering the bell-shaped distribution of the non-salient weights, we propose an optimal splitting search to group and binarize them accurately. BiLLM achieving for the first time high-accuracy inference (e.g. 8.41 perplexity on LLaMA2-70B) with only 1.08-bit weights across various LLMs families and evaluation metrics, outperforms SOTA quantization methods of LLM by significant margins. Moreover, BiLLM enables the binarization process of the LLM with 7 billion weights within 0.5 hours on a single GPU, demonstrating satisfactory time efficiency. </p>
    </div>
</div>

</div>
</div>

<div class='paper-box'><div class='paper-box-image'><div><div class="badge">Arxiv</div><img src='https://raw.githubusercontent.com/Aaronhuang-778/SliM-LLM/main/imgs/ohq.png' alt="sym" width="100%"></div></div>
<div class='paper-box-text' markdown="1">

[**On-Chip Hardware-Aware Quantization for Mixed Precision Neural Networks**](https://arxiv.org/abs/2309.01945) 

**Wei Huang**, Haotong Qin, Yangdong Liu, Jingzhuo Liang, Yulun Zhang, Ying Li, Xianglong Liu

- Combine IP-core-level chip runtime clock and power awareness with network sensitivity, achieving a better balance of computational efficiency and accuracy on edge devices.
- Allow target networks to be compressed and deployed with high accuracy on edge chips with limited computational resources and ultra-low power consumption.
- Efficiently perform online quantization and optimization without additional devices or data access.

<div style="display: inline">
    <a href="https://arxiv.org/abs/2309.01945"> <strong>Paper</strong></a>
    <a class="fakelink" onclick="$(this).siblings('.abstract').slideToggle()" ><strong>Abstract</strong></a>
    <div class="abstract"  style="overflow: hidden; display: none;">  
        <p> Low-bit quantization emerges as one of the most promising compression approaches for deploying deep neural networks on edge devices. Mixed-precision quantization leverages a mixture of bit-widths to unleash the accuracy and efficiency potential of quantized models. However, existing mixed-precision quantization methods rely on simulations in high-performance devices to achieve accuracy and efficiency trade-offs in immense search spaces. This leads to a non-negligible gap between the estimated efficiency metrics and the actual hardware that makes quantized models far away from the optimal accuracy and efficiency, and also causes the quantization process to rely on additional high-performance devices. In this paper, we propose an On-Chip Hardware-Aware Quantization (OHQ) framework, performing hardware-aware mixed-precision quantization on deployed edge devices to achieve accurate and efficient computing. Specifically, for efficiency metrics, we built an On-Chip Quantization Aware pipeline, which allows the quantization process to perceive the actual hardware efficiency of the quantization operator and avoid optimization errors caused by inaccurate simulation. For accuracy metrics, we propose Mask-Guided Quantization Estimation technology to effectively estimate the accuracy impact of operators in the on-chip scenario, getting rid of the dependence of the quantization process on high computing power. By synthesizing insights from quantized models and hardware through linear optimization, we can obtain optimized bit-width configurations to achieve outstanding performance on accuracy and efficiency. We evaluate inference accuracy and acceleration with quantization for various architectures and compression ratios on hardware. OHQ achieves 70% and 73% accuracy for ResNet-18 and MobileNetV3, respectively, and can reduce latency by 15~30% compared to INT8 on real deployment. </p>
    </div>
</div>

</div>
</div>



# 📖 Educations
- Ph.D. in Electrical and Computer Engineering, The University of Hong Kong (enrolled in September 2023).
- *2019.09 - 2023.06*, B.Eng. in Computer Science, School of Computer Science and Engineering, Beihang University.
  

# 🗒️ Academic Services

- Conference Reviewer: ICLR, Neurips, ICML, ECCV, CVPR, ICCV
- Journal Reviewer: IEEE TPAMI, Neural Networks. 
- Program Committee member for Practical Deep Learning Workshop, IEEE CAI 2024.


# 🎖 Honors and Awards 
 
-2023 Outstanding Graduate, Beihang University.
  
-2023 Outstanding Project of the 16th National College Student Innovation and Entrepreneurship Competition, China.

-2022 Outstanding Project of the 15th National College Student Innovation and Entrepreneurship Competition, China.



# 💻 Internships & Teaching Services
- Research internship, Efficient AI Group, NVIDIA Research (started in March 2026).
- *2025.06 - 2026.02*, Multimodal Large Language Model Intern, NVIDIA.
- *2022.09 - 2023.01*, AI algorithm internship on model inference acceleration, [Enflame](https://www.linkedin.com/company/enflame/), China.
- *2022.08 - 2023.01*, TA for **Frontiers in Artificial Intelligence**, Beihang University.
- *2022.08 - 2023.01*, TA for **Computer Hardware Basics**, the head of TA team, Beihang University.
- *2021.08 - 2022.01*, TA for **Computer Hardware Basics**, the head of TA team, Beihang University.
- *2021.03 - 2021.06*, TA for **Discrete Mathematics**, the head of TA team, Beihang University.
