<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.webp">
    <img src="assets/hero-light.webp" width="100%" alt="MonoCarta mapping the word rahul in 3D: a camera moves past the letters, points appear, and the finished map reads rahul.">
  </picture>
  <br>
  <sub>A real <a href="https://github.com/rahulji0805/MonoCarta">MonoCarta</a> map, built from a <a href="hero">rendered video</a> of the letters. It got no depth and no camera poses.</sub>
</p>

<h1 align="center">Rahul Bhukal</h1>

<p align="center">
  I write CUDA and computer vision code, mostly for turning images into 3D and doing it fast.<br>
  Third-year ECE at DCRUST Murthal. Computer Vision Intern at Tata Communications, summer 2026.<br>
  AWS Certified AI Practitioner.
</p>

<p align="center">
  <a href="mailto:bhukalrahul9745@gmail.com">Email</a> &nbsp;&nbsp;
  <a href="https://linkedin.com/in/rahul-bhukal">LinkedIn</a> &nbsp;&nbsp;
  <b>Open to GPU and computer vision internships and remote contracts</b>
</p>

<br>

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/rahulji0805/MonoCarta"><img src="assets/monocarta.webp" width="100%" alt="A phone video of a desk becoming a 3D point cloud"></a>
      <h3><a href="https://github.com/rahulji0805/MonoCarta">MonoCarta</a></h3>
      One ordinary camera in, a 3D map out. Monocular SLAM with my own tracking, bundle adjustment and loop closure. <b>1.2 cm</b> error on TUM <code>fr2_desk</code>.
      <br><br><sub>Python, CUDA, OpenCV, ALIKED + LightGlue</sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/rahulji0805/RayTracerCUDA"><img src="assets/raytracer.webp" width="100%" alt="Camera circling a ray-traced scene of 168 spheres on a checkerboard"></a>
      <h3><a href="https://github.com/rahulji0805/RayTracerCUDA">RayTracerCUDA</a></h3>
      One CUDA thread per pixel. <b>370+ FPS</b> live at 720p on a laptop RTX 4060, and <b>988x</b> faster than the OpenMP CPU version at 4K (kernel time only).
      <br><br><sub>CUDA C++, OpenMP, Win32</sub>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <a href="https://github.com/rahulji0805/bodymaps-ct-inference-demo"><img src="assets/bodymaps.webp" width="100%" alt="Organs being highlighted one by one on an abdominal CT slice"></a>
      <h3><a href="https://github.com/rahulji0805/bodymaps-ct-inference-demo">BodyMaps CT demo</a></h3>
      Upload an abdominal CT scan in the browser and get <b>9 organs</b> segmented on the GPU by the SuPreM model.
      <br><br><sub>FastAPI, React, Docker</sub>
    </td>
    <td valign="top">
      <a href="https://github.com/rahulji0805/MoonVision-AI"><img src="assets/moonvision.webp" width="100%" alt="Dashboard raising an alarm when a person steps into the restricted zone"></a>
      <h3><a href="https://github.com/rahulji0805/MoonVision-AI">MoonVision AI</a></h3>
      Watches a live camera and raises an alarm when someone stays in a restricted zone for <b>5 seconds</b>. Saves a screenshot and logs every alert.
      <br><br><sub>YOLOv8, OpenCV, FastAPI, React, Socket.IO</sub>
    </td>
  </tr>
</table>

### Tech stack

<table>
  <tr>
    <td><b>GPU</b></td>
    <td><img src="assets/icons/cuda.svg" width="16" height="16" alt=""> CUDA C++ &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/cpp.svg" width="16" height="16" alt=""> C++17 &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/cmake.svg" width="16" height="16" alt=""> CMake &nbsp;&nbsp;&nbsp;
      Thrust &nbsp;&nbsp;&nbsp;
      OpenMP</td>
  </tr>
  <tr>
    <td><b>Vision</b></td>
    <td><img src="assets/icons/opencv.svg" width="16" height="16" alt=""> OpenCV &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/pytorch.svg" width="16" height="16" alt=""> PyTorch &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/yolo.svg" width="16" height="16" alt=""> YOLOv8 &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/mediapipe.svg" width="16" height="16" alt=""> MediaPipe</td>
  </tr>
  <tr>
    <td><b>ML and data</b></td>
    <td><img src="assets/icons/python.svg" width="16" height="16" alt=""> Python &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/numpy.svg" width="16" height="16" alt=""> NumPy &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/sklearn.svg" width="16" height="16" alt=""> scikit-learn</td>
  </tr>
  <tr>
    <td><b>Shipping</b></td>
    <td><img src="assets/icons/docker.svg" width="16" height="16" alt=""> Docker &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/fastapi.svg" width="16" height="16" alt=""> FastAPI &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/react.svg" width="16" height="16" alt=""> React &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/linux.svg" width="16" height="16" alt=""> Linux &nbsp;&nbsp;&nbsp;
      <img src="assets/icons/git.svg" width="16" height="16" alt=""> Git &nbsp;&nbsp;&nbsp;
      AWS</td>
  </tr>
</table>

### Open source

- **gprMax** (radar simulation on CPU and GPU): [CPU socket count now parsed correctly on non-English systems](https://github.com/rahulji0805/gprMax/tree/fix/lscpu-locale)
- **OpenVINO** (Intel's inference toolkit): [output port handling for multi-output custom GPU layers](https://github.com/rahulji0805/openvino/tree/fix/gpu-custom-layer-output-port)

<details>
<summary><b>All repositories</b></summary>

| GPU and 3D | |
|---|---|
| [MonoCarta](https://github.com/rahulji0805/MonoCarta) | 3D maps and camera path from a single video |
| [RayTracerCUDA](https://github.com/rahulji0805/RayTracerCUDA) | Real-time ray tracer in CUDA C++ |
| [cuda-image-processor](https://github.com/rahulji0805/cuda-image-processor) | Batch grayscale and Sobel edges, using shared-memory tiling |

| Computer vision | |
|---|---|
| [MoonVision-AI](https://github.com/rahulji0805/MoonVision-AI) | YOLOv8 intrusion alerts for restricted zones, with a live dashboard |
| [bodymaps-ct-inference-demo](https://github.com/rahulji0805/bodymaps-ct-inference-demo) | Organ segmentation on CT scans, in the browser |
| [Visual-Cognitive-Load-and-Attention-Estimation](https://github.com/rahulji0805/Visual-Cognitive-Load-and-Attention-Estimation) | Attention level from blinks, gaze and head movement |
| [Automated_Quality_Inspection_System](https://github.com/rahulji0805/Automated_Quality_Inspection_System) | Finds defective gears with OpenCV |
| [Real-Time-Monocular-Vision-Pipeline](https://github.com/rahulji0805/Real-Time-Monocular-Vision-Pipeline) | Modular webcam filters and edge detection |

| AI, robotics and apps | |
|---|---|
| [The-AI-Authority-Effect](https://github.com/rahulji0805/The-AI-Authority-Effect) | Platform for a planned study: do people follow the AI or the manager? |
| [shl-agent](https://github.com/rahulji0805/shl-agent) | Chat agent that recommends hiring assessments |
| [Autonomous_Robot_Navigation](https://github.com/rahulji0805/Autonomous_Robot_Navigation) | A* path planning around obstacles |
| [student_management_system](https://github.com/rahulji0805/student_management_system) | Django attendance and records, with role-based access |
| [storyspark](https://github.com/rahulji0805/storyspark) | Journaling app with streaks and a year heatmap |

| Security | |
|---|---|
| [drone-ids](https://github.com/rahulji0805/drone-ids) | Onboard intrusion detection for drones |
| [AI-BUILDATHON-HONEYPOT](https://github.com/rahulji0805/AI-BUILDATHON-HONEYPOT) | Agent that keeps scammers talking and collects evidence |
| [Security-Log-Analyzer](https://github.com/rahulji0805/Security-Log-Analyzer) | Flags brute-force logins in auth logs |
| [cloud-security-monitoring](https://github.com/rahulji0805/cloud-security-monitoring) | AWS hardening and monitoring design |
| [Threat-Detection-Hardening-Monitoring](https://github.com/rahulji0805/Cybersecurity-Infrastructure_Threat-Detection-Hardening-Monitoring) | Defensive infrastructure design notes |
| [Human-Centric-Cybersecurity-Exploration](https://github.com/rahulji0805/Human-Centric-Cybersecurity-Exploration) | Notes on human behaviour in security decisions |

</details>

