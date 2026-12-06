# EmbodiedAR

**在手机相机里选中桌上的实物，让虚拟 Franka Panda 把它拿起来。** EmbodiedAR 将手机视频中的桌面、物体网格和机械臂放进同一个坐标系。用户可以编辑底座、抓取位姿和搬运轨迹，并在原画面中看到 Isaac Sim 算出的接触、抬升、放置或掉落。

正式版本为 **1.7.0**。客户端为 Android，感知推理与刚体仿真在局域网 Linux 服务器上运行。抓放只作用于虚拟物体。

## 从桌面到一次抓放

1. 手机与服务器接入同一局域网，打开 **EmbodiedAR** 并允许相机权限。在右上角连接设置中填写服务器地址。当前部署为 `http://10.134.95.36:18859`。
2. 点 **打开相机 → 无卡定位**，在有纹理的水平桌面上点一下，缓慢横移手机。画面出现工作区和 Panda 后即可扫描。镜头到桌面的垂直高度可选填，用于约束尺度。有定位图时可切换到 **定位图**，填入实测黑框宽度，再点选真实桌面。定位图可以竖放在屏幕上。[可显示或打印的定位图](mobile/web/marker.html)
3. 点 **扫描物体**，保留默认的 **少视角精扫**，点实物本身。手机沿桌边横移，再略微抬高，让顶面和侧面同时入镜。系统从视频里自动选几何帧，提示可以生成时点 **重建模型**。默认扫描宽、高上限各 20 cm。靠墙的物体可以从同一侧拍摄，取景范围可以超出绿色工作区。
4. 模型出现后，点绿色工作区中的放置点，再点 **执行提取**。如果原位置超出机械臂可达范围，可以先编辑底座，或用 **指定仿真入场点** 把模型放进仿真。已有网格可直接 **导入 GLB**，文件上限为 8 MB，可填写实测最长边。
5. 长按模型、左右或上下拖动可改变夹爪朝向和接触高度。长按青色轨迹可调整搬运路线。上拉底部把手可手绘轨迹、调整高度或打开仿真视频。物体中途滑脱时会继续落到桌面，机械臂尝试回到抓取前的位置。落下的模型保留到下一次有效抓取开始。

## 系统如何工作

| 环节 | 输入与处理 | 输出 |
| --- | --- | --- |
| 桌面定位 | Android 后置相机、惯性传感器、画面特征和 MoGe-2 深度；定位图模式同时观测 AprilTag | 真实平面与相机位姿 |
| 物体跟踪 | 点击提示驱动 SAM 2.1 分割，Cutie 维持跨帧身份；另有 YOLO 和 GrabCut 分割路径 | 前景轮廓、经过筛选的取景帧 |
| 少视角重建 | Hunyuan3D-2mini Turbo 在取景期间生成形状，DA3 多视角深度及轮廓约束可见表面。保留 Giant 细化与 SuperFlex 补全路径 | 带尺度估计的三角网格和重建来源 |
| 抓放仿真 | Isaac Sim 4.5 建立可见网格与凸包碰撞体，用 Lula、RMPflow、PhysX 执行和检查抓放 | 关节位姿、物体刚体姿态、夹爪接触和任务状态 |
| 手机渲染 | WebGL 把机器人与物体叠加到本机实时视频，另一路 MJPEG 展示仿真相机 | AR 操作视图与独立仿真视图 |

少视角模式最多保留 4 张几何帧。首帧到第二个有效机位之间建立物体身份，后台生成与后续取景重叠。接口返回的 `reconstruction.generative_prior.status` 表示本次网格实际采用的路径，`applied` 表示生成形状已经配准到观测。**视频自动提取**也使用连续视频，可用较少视角生成模型。

## 服务器启动

验收部署使用 Linux x86-64、Python 3.10、Isaac Sim 4.5.0，以及两张 24 GB GPU（RTX 4090 与 4090 D）。感知进程使用 PyTorch 2.14.1+cu130。网关提供局域网 HTTP API，感知和 Isaac 仅监听回环地址。

| 组件 | 地址或目录 |
| --- | --- |
| 手机 API 网关 | `10.134.95.36:18859` |
| 感知服务 / Isaac 服务 | `127.0.0.1:18838` / `127.0.0.1:18784` |
| 项目源码 | `~/Project/yo/embodied-ar` |
| 权重与推理库 | `~/.local/share/embodied-ar/runtime` |
| 服务日志、运行中的 USD 和任务记录 | `~/.local/state/embodied-ar` |

在已配置的服务器上，从源码根目录执行以下命令。命令会跳过已存在的会话。首次启动需要等待模型预热和仿真场景加载。

```bash
cd ~/Project/yo/embodied-ar
for component in perception isaac gateway; do
  name="embodied-ar-$component"
  tmux has-session -t "=$name" 2>/dev/null ||
    tmux new-session -d -s "$name" -c "$PWD" "bash scripts/service.sh $component"
done
curl -fsS http://10.134.95.36:18859/api/v1/perception/health
curl -fsS http://10.134.95.36:18859/api/v1/health
```

感知应返回 `ready: true`、`generative_shape_prior: true` 和 `object_tracking: "Cutie"`。仿真就绪时返回 `backend: "isaac"`、`ready: true`。若手机连不上，先在电脑上访问这两个接口，然后核对手机设置中的 IP、端口和局域网连通性。若返回 502，查看相应后端的 `perception.log` 或 `isaac.log`。停止某个服务前，确认仿真的 `active_task_id` 为空，再执行例如 `tmux kill-session -t =embodied-ar-isaac`。

### 在其他服务器部署

感知和仿真使用独立解释器。已有环境迁移时，在兼容的 Linux、NVIDIA 驱动及 CUDA 环境中恢复源码、完整的运行资产目录以及两套 Python 环境。复制运行资产时保留符号链接，例如 `rsync -a`。Isaac 首次加载 Franka 需要可访问 NVIDIA 4.5 资产服务或已有本地缓存，使用本地 USD 可通过 `python -m server.main --franka-usd /path/to/franka.usd` 指定。

| 设置 | 默认值与用途 |
| --- | --- |
| `EMBODIEDAR_RUNTIME` | `~/.local/share/embodied-ar/runtime`，推理库和权重根目录 |
| `EMBODIEDAR_VISION_PYTHON` | `~/miniforge3/envs/drive/bin/python`，运行推理与网关 |
| `EMBODIEDAR_ISAAC_PYTHON` | `~/miniforge3/envs/isaac_sim_env/bin/python`，运行仿真 |
| `EMBODIEDAR_HOST` / `EMBODIEDAR_PORT` | 网关默认绑定 `0.0.0.0:18859`，可指定局域网网卡 |
| `EMBODIEDAR_STATE` | 日志和仿真输出目录 |
| `EMBODIEDAR_JOINT_DEVICE` / `EMBODIEDAR_DEPTH_DEVICE` | 默认分别为 `cuda:0` 和 `cuda:1` |
| `EMBODIEDAR_ISAAC_GPU` | 默认使用 GPU 1 渲染 |

使用自定义变量时，在对应启动命令内设置，例如 `tmux new-session -d -s embodied-ar-gateway -c "$PWD" 'EMBODIEDAR_HOST=192.168.1.20 bash scripts/service.sh gateway'`。换地址后同步修改手机连接设置。

### 运行资产与上游来源

以下目录位于 `EMBODIEDAR_RUNTIME` 下。权重按各上游条款单独获取。若从零组装运行环境，先安装对应平台版本的 Isaac Sim，再准备下表中的模型和 Python 依赖。发布脚本使用离线权重，首次启动不会自动下载。完整加载路径与设备分配见 [感知启动脚本](scripts/perception.sh)。

| 目录 | 内容与出处 |
| --- | --- |
| `hunyuan/` | `model.fp16.safetensors`、`config.yaml`、`src/hy3dgen`、`deps` 中的 diffusers 0.32.2。使用固定上游提交，并在其根目录执行 `patch -p1 < /path/to/scripts/hunyuan-shape-runtime.patch`。[源码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a) · [权重](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6/hunyuan3d-dit-v2-mini-turbo) |
| `weights/da3-large-1.1/` 和 `detail/` | 两者均含 `config.json`、`model.safetensors`，分别用于多视角深度与细化。[DA3 源码](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) · [Large 权重](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c) · [Giant 权重](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19) |
| `weights/` | `moge-2-vits-normal.pt`、`cutie-small-mega.pth`、`sam2.1_t.pt`、`yolo11n-seg.pt` 及 `hub/` 中的 DINO 配置。[MoGe](https://github.com/microsoft/MoGe) · [Cutie](https://github.com/hkchengrex/Cutie) · [Ultralytics 资产](https://github.com/ultralytics/assets/releases/tag/v8.3.0) · [DINO](https://huggingface.co/facebook/dino-vitb16) |
| `xfeat/`、`superflex/` | XFeat 的 `modules/` 与 `weights/xfeat.pt`。SuperFlex 使用 `superflex-main/superflex/` 与 robust 检查点 `weights/{config.yaml,ckpt.pt}`。[XFeat](https://github.com/verlab/accelerated_features) · [SuperFlex](https://github.com/GabrielTavernini/superflex) |
| `deps/`、`native/` | 感知库及与 Python 3.10 ABI 匹配的扩展，包含 Open3D、pycolmap、trimesh、Numba，以及 edt 3.0.0、manifold3d 3.5.5、orjson 3.11.7。源码版本目录由启动脚本指定。 |

发布所用 Hunyuan FP16 权重的 SHA-256 为 `bdbcef30dd0149a281e17d5b5b1fdad1122c904e098a42f3100e04e03c247bc4`。

## 构建 Android 客户端

使用 PowerShell 7、Python 3、JDK 17、Android SDK Platform 35 和 Build Tools 36.0.0。脚本直接编译 APK，界面、WebGL 着色器和配置均打包到应用内。最低 Android 版本为 8.0（API 26）。

```powershell
pwsh -File mobile/android/build.ps1
# 自定义服务器，并覆盖安装到通过 USB 授权的手机
pwsh -File mobile/android/build.ps1 -Endpoint http://192.168.1.20:18859 -Install
```

默认工具目录为 `%LOCALAPPDATA%\EmbodiedAR\sdk`，安装包写入 `%LOCALAPPDATA%\EmbodiedAR\releases\EmbodiedAR.apk`。可通过 `-JavaHome`、`-SdkPlatform`、`-BuildTools`、`-OutputDirectory` 指定其他位置。安装步骤使用 `sdk\platform-tools\adb.exe`。

本机从 `%LOCALAPPDATA%\EmbodiedAR\keys\embodiedar.jks` 签名。其他开发者使用自己的密钥时传入 `-KeyStore`，并设置 `EMBODIEDAR_KEYSTORE_PASSWORD`。覆盖现有安装需要相同的签名和包名 `org.embodiedar.v1`。应用版本为 `1.7.0`，Android versionCode 为 `17`。

## 代码导航

| 目录 | 职责 |
| --- | --- |
| [mobile/android](mobile/android/) | Android 相机与传感器权限、WebView 原生桥接、应用图标和构建 |
| [mobile/web](mobile/web/) | 视频操作面、WebGL 渲染、轮廓跟踪、位姿平滑、轨迹编辑和定位图 |
| [perception](perception/) | 桌面定位、点选分割、跨帧跟踪、多视角重建、生成形状配准与 GLB 转换 |
| [server](server/) | Isaac 场景、任务 API、路径与可达性检查、接触抓取及掉落恢复 |
| [protocol](protocol/) | 桌面坐标约定、工作范围、抓放任务与状态的 JSON Schema |
| [scripts](scripts/) | 网关、运行入口和 Hunyuan 推理适配补丁 |

桌面采用米制 `(u, v, h)` 坐标，`h` 是距桌面的高度。绿色区域按 Panda 底座计算，外半径 85.5 cm、底座净空 20 cm、扇区 300°。服务在执行前还会用夹爪朝向与搬运高度进行逆运动学检查。

## 验证与边界

在荣耀 Magic4 的实拍视频回放中，四件物体各重复三次，使用同一套模型与参数。从客户端发出最后一张几何帧到读完整幅网格，12 次测得 **0.828–0.918 秒**。这段计时不含前期取景、服务冷启动和机械臂运动。四件物体首轮的取景时间为 **6.25–19.25 秒**。

同侧 RGB 视频只能约束可见表面。未露出的背面、孔洞和透明部位可能与实物不同。缺少已知长度时，单目几何也无法验证绝对尺寸。自动抓取还受局部宽度、质心和夹爪可达性影响。一次扫描成功后，仍可能需要调整抓取面或入场位置。

## 第三方许可

前端随附的 js-aruco2 与 jsfeat 使用各自的许可文件。Isaac Sim、各上游模型及其权重分别适用各自的软件或模型许可。当前仓库尚未为本项目原创代码指定分发许可证。[js-aruco2 许可](mobile/web/vendor/LICENSE.txt) · [jsfeat 许可](mobile/web/vendor/jsfeat-LICENSE.txt) · [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/) · [Hunyuan3D 许可](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/f8db63096c8282cb27354314d896feba5ba6ff8a/LICENSE)
