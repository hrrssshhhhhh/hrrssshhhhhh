<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=220&section=header&text=Harsh%20Jogani&fontSize=64&fontColor=ffffff&fontAlignY=36&desc=ML%20Systems%20%C2%B7%20Full-stack%20%C2%B7%20Next%20level%20loading...&descSize=20&descAlignY=58&animation=fadeIn" alt="Harsh Jogani" width="100%" />
</p>

<p align="center">
  <img src="assets/avatar-enhanced.png" alt="Harsh Jogani" width="230" />
  &nbsp;&nbsp;
  <img src="assets/avatar-voxel-3d.gif" alt="Harsh Jogani as a 3D voxel model" width="230" />
  &nbsp;&nbsp;
  <img src="assets/avatar-minecraft.png" alt="Harsh Jogani as a Minecraft-style block portrait" width="230" />
</p>
<p align="center"><sub>the real one &nbsp;·&nbsp; built block by block &nbsp;·&nbsp; player skin</sub></p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&pause=1200&color=58A6FF&center=true&vCenter=true&width=640&lines=I+build+software+and+then+measure+it.;Model+serving+%C2%B7+dynamic+batching+%C2%B7+ONNX+%2F+INT8;Neuroevolution+from+scratch+in+TypeScript;Medical+image+segmentation+with+PyTorch;Next+chapter+loading...+%F0%9F%8E%93" alt="Typing intro" />
</p>

<p align="center">
  <a href="https://portfolio-drab-one-86.vercel.app"><img src="https://img.shields.io/badge/Portfolio-0f2027?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio" /></a>
  <a href="https://www.linkedin.com/in/harsh-jogani-bb5222265/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
  <a href="https://portfolio-drab-one-86.vercel.app/harsh-jogani-resume.pdf"><img src="https://img.shields.io/badge/R%C3%A9sum%C3%A9-2c5364?style=for-the-badge&logo=readdotcv&logoColor=white" alt="Résumé" /></a>
  <a href="mailto:harshjogani1303@gmail.com"><img src="https://img.shields.io/badge/Email-203a43?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" /></a>
</p>

## About me

I build software and then measure it. Most of my recent work is about ML systems: how models get served, how they learn, and how you can tell whether a design choice actually helped.

- 💼 Software Developer at Multitrade Softech, Ahmedabad (Python, relational databases)
- 🎓 B.Tech in Information Technology, Gandhinagar University, 2022–2026, CGPA 9.12/10 (9.67 in the final semester)
- 🏆 Best 7th Semester Project Award, Gandhinagar University
- 🎓 Next quest: going deeper into ML systems research

## Selected work

### 🚢 [Ferry: batched model serving](https://github.com/hrrssshhhhhh/Ferry-Batched-Model-Serving)
`Python` `FastAPI/Uvicorn` `PyTorch` `ONNX Runtime` `Redis` `Prometheus` `Docker`

A model-serving server written from scratch. A hand-written dynamic batcher (size-or-timeout, the approach Triton and Ray Serve use) groups concurrent requests for ResNet-50 and DistilBERT. Under overload it answers 429 instead of letting the queue grow forever, and it can swap model versions while serving.

- At 50 concurrent users, batching serves DistilBERT about 1.25x faster than a tuned unbatched server (140 vs 112 req/s). On CPU it makes ResNet-50 about 0.8x as fast, and the results write-up explains why
- Backends: PyTorch, ONNX Runtime fp32 and INT8, each export checked for accuracy against the weights it came from
- Swap load test: model versions switched every 15 s during a 90 s, 30-user run with 0 failed requests

### 🏎️ [Learning to race](https://github.com/hrrssshhhhhh/learning-to-race) · [live](https://learning-to-raceeee.vercel.app) · [results](https://learning-to-raceeee.vercel.app/results.html)
`TypeScript` `Three.js` `neuroevolution`

100 cars and 100 bikes teach themselves to drive any track you draw. The neural network, genetic algorithm, physics and sensors are written from scratch with no ML libraries. Runs are seeded and use a fixed timestep, so every experiment can be reproduced.

- Trained on one track, the population completes a lap on 59% of attempts across 50 unseen tracks (random networks: 0%)
- After learning one track, cars learn a new one in a median of 1 generation instead of 11.5 (20 of 20 pairs, p < 0.001)
- Results come with 95% bootstrap confidence intervals and Wilcoxon signed-rank tests, and the report covers where transfer fails

### 🧠 [NeuroSeg-ICH](https://github.com/hrrssshhhhhh/NeuroSeg-ICH)
`Python` `PyTorch` `medical imaging`

Segments intracranial hemorrhage in brain CT scans with a Residual U-Net written from scratch, trained on PhysioNet CT-ICH. Combined BCE and Dice loss handles the heavy class imbalance. Best validation Dice is 0.63. Final-year project.

### 🫒 [Olive](https://github.com/hrrssshhhhhh/OliveAI) · [live](https://olive-ai-dusky.vercel.app)
`Next.js` `Postgres` `Supabase` `Groq`

An AI chat assistant with streaming replies, model-driven web search, saved conversations and per-user rate limits.

### 📄 [LeaseGen](https://github.com/hrrssshhhhhh/LeaseGen) · [live](https://lease-gen-coral.vercel.app)
`React` `Flask` `SQLite` `JWT`

Creates, manages and exports residential lease agreements as PDFs, with per-user data isolation.

## Toolbox

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,pytorch,fastapi,redis,docker,prometheus,grafana,ts,react,nextjs,nodejs,flask,postgres,supabase,kotlin,java,firebase,c,git,linux&perline=10" alt="Skills" />
</p>

## Next up

- Ferry: measuring the latency cost of batching wait time and backpressure under 2x overload

## Contributions in 3D

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="profile-3d-contrib/profile-night-rainbow.svg" />
    <source media="(prefers-color-scheme: light)" srcset="profile-3d-contrib/profile-season-animate.svg" />
    <img src="profile-3d-contrib/profile-night-rainbow.svg" alt="3D contribution graph" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dist/github-snake-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="dist/github-snake.svg" />
    <img src="dist/github-snake-dark.svg" alt="Contribution snake" />
  </picture>
</p>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=120&section=footer" alt="" width="100%" />
