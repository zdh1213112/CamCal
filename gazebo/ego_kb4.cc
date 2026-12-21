// Gazebo Fortress system. Trace the actual visual geometry of the loaded world.
// Sensor axes follow OpenCV (+Z optical, +X right, +Y down).
#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/Model.hh>
#include <ignition/gazebo/components/Model.hh>
#include <ignition/gazebo/Util.hh>
#include <ignition/gazebo/components/CustomSensor.hh>
#include <ignition/gazebo/components/Visual.hh>
#include <ignition/gazebo/components/Geometry.hh>
#include <ignition/gazebo/components/Material.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>
#include <ignition/msgs/image.pb.h>
#include <sdf/Mesh.hh>
#include <sdf/Box.hh>
#include <sdf/Material.hh>
#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <embree3/rtcore.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <array>
#include <map>

namespace sim = ignition::gazebo;
namespace comp = sim::components;
namespace fs = std::filesystem;
using Pose = ignition::math::Pose3d;
using V = cv::Vec3f;
using UV = cv::Vec2f;
using Image = ignition::msgs::Image;
using ECM = sim::EntityComponentManager;
namespace {
cv::Matx33f rotation(const Pose &p) {
  ignition::math::Matrix3d r(p.Rot());
  cv::Matx33f out;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out(i, j) = r(i, j);
  return out;
}
V origin(const Pose &p) { return V(p.Pos().X(), p.Pos().Y(), p.Pos().Z()); }
struct Surface {
  sim::Entity entity;
  std::vector<V> pts;
  std::vector<cv::Vec3i> faces;
  std::vector<UV> uv;
  cv::Mat tex;
  V color{170, 175, 180};
  RTCGeometry mesh = nullptr;
  Pose last;
  bool initialized = false;
  void load(const sdf::Geometry &g) {
    if (g.BoxShape()) {
      auto size = g.BoxShape()->Size();
      for (int i = 0; i < 8; ++i)
        pts.emplace_back((i & 1 ? .5 : -.5) * size.X(), (i & 2 ? .5 : -.5) * size.Y(),
                         (i & 4 ? .5 : -.5) * size.Z());
      faces = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
               {1, 3, 7}, {1, 7, 5}, {3, 2, 6}, {3, 6, 7}, {2, 0, 4}, {2, 4, 6}};
    } else if (g.MeshShape()) {
      std::string file = g.MeshShape()->Uri();
      if (file.rfind("file://", 0) == 0)
        file.erase(0, 7);
      Assimp::Importer loader;
      auto sc = loader.ReadFile(file, aiProcess_Triangulate | aiProcess_PreTransformVertices);
      if (!sc)
        throw std::runtime_error("mesh: " + file + " " + loader.GetErrorString());
      auto scale = g.MeshShape()->Scale();
      for (unsigned m = 0; m < sc->mNumMeshes; ++m) {
        auto part = sc->mMeshes[m];
        int base = pts.size();
        for (unsigned j = 0; j < part->mNumVertices; ++j) {
          auto v = part->mVertices[j];
          pts.emplace_back(v.x * scale.X(), v.y * scale.Y(), v.z * scale.Z());
          if (part->HasTextureCoords(0)) {
            auto q = part->mTextureCoords[0][j];
            uv.emplace_back(q.x, 1 - q.y);
          }
        }
        for (unsigned j = 0; j < part->mNumFaces; ++j) {
          auto f = part->mFaces[j].mIndices;
          faces.emplace_back(base + f[0], base + f[1], base + f[2]);
        }
        aiString path;
        if (sc->mMaterials[part->mMaterialIndex]->GetTexture(aiTextureType_DIFFUSE, 0, &path) ==
            AI_SUCCESS) {
          tex = cv::imread((fs::path(file).parent_path() / path.C_Str()).string(),
                           cv::IMREAD_GRAYSCALE);
          if (tex.empty() || uv.size() != pts.size())
            throw std::runtime_error("Invalid texture " + file);
        }
      }
    }
  }
  bool update(const ECM &ecm) {
    auto p = sim::worldPose(entity, ecm);
    if (initialized && p == last)
      return false;
    last = p;
    initialized = true;
    auto r = rotation(p);
    auto t = origin(p);
    auto buf = static_cast<V *>(rtcGetGeometryBufferData(mesh, RTC_BUFFER_TYPE_VERTEX, 0));
    for (size_t i = 0; i < pts.size(); ++i)
      buf[i] = r * pts[i] + t;
    rtcUpdateGeometryBuffer(mesh, RTC_BUFFER_TYPE_VERTEX, 0);
    rtcCommitGeometry(mesh);
    return true;
  }
  V sample(const RTCHit &hit) const {
    if (!tex.empty()) {
      auto f = faces[hit.primID];
      UV a = uv[f[0]] * (1 - hit.u - hit.v) + uv[f[1]] * hit.u + uv[f[2]] * hit.v;
      float value = tex.at<uchar>(std::clamp(int(a[1] * tex.rows), 0, tex.rows - 1),
                                  std::clamp(int(a[0] * tex.cols), 0, tex.cols - 1));
      return V::all(12 + .91 * value);
    }
    V n(hit.Ng_x, hit.Ng_y, hit.Ng_z);
    return color * (.55f + .43f * std::abs(n.dot(V(-.46, -.45, .76))) /
                               std::max(1e-12f, float(cv::norm(n))));
  }
};
struct Lens {
  sim::Entity id = sim::kNullEntity;
  cv::Mat dirs;
  ignition::transport::Node::Publisher pub;
  void init(std::istream &in) {
    int w, h;
    double fx, fy, cx, cy, a, b, c, d;
    if (!(in >> w >> h >> fx >> fy >> cx >> cy >> a >> b >> c >> d))
      throw std::runtime_error("Missing KB4 calibration");
    dirs.create(h, w, CV_32FC3);
    std::vector<double> lut(30001);
    for (int j = 0; j <= 30000; ++j) {
      double x = j * .0001, th = x;
      if (j)
        th = lut[j - 1];
      for (int i = 0; i < 5; ++i) {
        double u = th * th;
        double deriv = 1 + u * (3 * a + u * (5 * b + u * (7 * c + 9 * d * u)));
        if (deriv < .01) {
          th = -1;
          break;
        }
        th -= (th * (1 + u * (a + u * (b + u * (c + u * d)))) - x) / deriv;
      }
      lut[j] = th;
      if (th < 0) {
        std::fill(lut.begin() + j, lut.end(), -1);
        break;
      }
    }
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        double u = (x - cx) / fx, v = (y - cy) / fy, r = std::hypot(u, v);
        int j = int(r * 10000);
        if (j >= 30000 || lut[j + 1] < 0)
          throw std::runtime_error("KB4 is not invertible on sensor");
        double th = lut[j] + (lut[j + 1] - lut[j]) * (r * 10000 - j);
        double scale = r > 0 ? std::sin(th) / r : 1;
        dirs.at<V>(y, x) = V(u * scale, v * scale, std::cos(th));
      }
  }
};
} // namespace
class EgoKB4 final : public sim::System,
                     public sim::ISystemConfigure,
                     public sim::ISystemPreUpdate,
                     public sim::ISystemPostUpdate {
  std::array<Lens, 4> lens;
  ignition::transport::Node node;
  std::vector<Pose> motion;
  std::vector<Surface> surfaces;
  RTCDevice device = nullptr;
  RTCScene scene = nullptr;
  fs::path feed;
  std::string headModel;
  sim::Entity head = sim::kNullEntity;
  int step = 0;
  bool failed = false;
  void build(const ECM &ecm) {
    device = rtcNewDevice("threads=8");
    if (!device)
      throw std::runtime_error("Embree initialization failed");
    scene = rtcNewScene(device);
    rtcSetSceneFlags(scene, RTC_SCENE_FLAG_DYNAMIC);
    rtcSetSceneBuildQuality(scene, RTC_BUILD_QUALITY_MEDIUM);
    int textured = 0;
    ecm.Each<comp::Visual, comp::Geometry>(
        [&](sim::Entity e, const auto *, const comp::Geometry *geom) {
          Surface s;
          s.entity = e;
          s.load(geom->Data());
          if (s.faces.empty())
            return true;
          if (auto mat = ecm.Component<comp::Material>(e)) {
            auto c = mat->Data().Diffuse();
            s.color = V(c.B(), c.G(), c.R()) * 255.f;
          }
          if (!s.tex.empty())
            ++textured;
          s.mesh = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
          rtcSetNewGeometryBuffer(s.mesh, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, sizeof(V),
                                  s.pts.size());
          auto idx = rtcSetNewGeometryBuffer(s.mesh, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12,
                                             s.faces.size());
          std::memcpy(idx, s.faces.data(), s.faces.size() * 12);
          s.update(ecm);
          rtcAttachGeometryByID(scene, s.mesh, surfaces.size());
          rtcReleaseGeometry(s.mesh);
          surfaces.push_back(std::move(s));
          return true;
        });
    ecm.Each<comp::CustomSensor, comp::Name>(
        [&](sim::Entity e, const auto *, const comp::Name *name) {
          for (int c = 0; c < 4; c++)
            if (name->Data() == "cam_" + std::to_string(c))
              lens[c].id = e;
          return true;
        });
    for (auto &l : lens)
      if (!l.id)
        throw std::runtime_error("Missing custom sensor on EGO");
    std::cerr << "EGO Gazebo: " << surfaces.size() << " meshes, " << textured
              << " textured faces, 4 KB4 cameras\n";
    if (textured != 5)
      throw std::runtime_error("Expected five textured meshes");
    rtcCommitScene(scene);
  }
  cv::Mat trace(const cv::Mat &dirs, const Pose &pose, bool color) {
    auto rot = rotation(pose);
    auto eye = origin(pose);
    cv::Mat img(dirs.size(), color ? CV_8UC3 : CV_8UC1);
    cv::parallel_for_(cv::Range(0, dirs.rows), [&](const cv::Range &range) {
      RTCIntersectContext ctx;
      rtcInitIntersectContext(&ctx);
      ctx.flags = RTC_INTERSECT_CONTEXT_FLAG_COHERENT;
      constexpr int batch = 256;
      alignas(64) RTCRayHit rays[batch];
      for (int i = range.start * dirs.cols, n = range.end * dirs.cols; i < n; i += batch) {
        int count = std::min(batch, n - i);
        for (int j = 0; j < count; ++j) {
          V d = rot * dirs.ptr<V>()[i + j];
          auto &r = rays[j];
          r.ray = {eye[0], eye[1], eye[2], .010f, d[0], d[1], d[2], 0, 8.f, 0xffffffff, 0, 0};
          r.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        }
        rtcIntersect1M(scene, &ctx, rays, count, sizeof(RTCRayHit));
        for (int j = 0; j < count; ++j) {
          auto &hit = rays[j].hit;
          V c = hit.geomID == RTC_INVALID_GEOMETRY_ID ? V(227, 222, 217)
                                                      : surfaces[hit.geomID].sample(hit);
          if (color)
            img.ptr<cv::Vec3b>()[i + j] = cv::Vec3b(c);
          else
            img.data[i + j] = uchar(.114 * c[0] + .587 * c[1] + .299 * c[2]);
        }
      }
    });
    if (!color)
      cv::GaussianBlur(img, img, {5, 5}, .8);
    return img;
  }

public:
  ~EgoKB4() override {
    if (scene)
      rtcReleaseScene(scene);
    if (device)
      rtcReleaseDevice(device);
  }
  void Configure(const sim::Entity &, const std::shared_ptr<const sdf::Element> &sdf, ECM &,
                 sim::EventManager &) override {
    cv::setNumThreads(8);
    headModel = sdf->Get<std::string>("head_model", "tn2610").first;
    if (auto dir = std::getenv("EGO_GZ_FEED"))
      feed = dir;
    auto file = sdf->Get<std::string>("intrinsics");
    std::ifstream in(file);
    for (int i = 0; i < 4; ++i) {
      lens[i].init(in);
      lens[i].pub = node.Advertise<Image>("/ego/cam_" + std::to_string(i) + "/image");
    }
    auto path = std::getenv("EGO_GZ_TRAJECTORY");
    std::ifstream poses(path ? std::string(path) : sdf->Get<std::string>("trajectory"));
    double x, y, z, r, p, w;
    while (poses >> x >> y >> z >> r >> p >> w)
      motion.emplace_back(x, y, z, r, p, w);
    if (motion.empty())
      throw std::runtime_error("No head motion");
  }
  void PreUpdate(const sim::UpdateInfo &info, ECM &ecm) override {
    if (info.paused || failed)
      return;
    if (!head)
      head = ecm.EntityByComponents(comp::Model(), comp::Name(headModel));
    if (!head) {
      failed = true;
      std::cerr << headModel << " missing\n";
      return;
    }
    if (!std::getenv("EGO_GZ_MANUAL"))
      sim::Model(head).SetWorldPoseCmd(ecm, motion[step % motion.size()]);
  }
  void PostUpdate(const sim::UpdateInfo &info, const ECM &ecm) override {
    if (info.paused || failed)
      return;
    try {
      bool needed = !feed.empty();
      for (auto &l : lens)
        needed |= l.pub.HasConnections();
      if (!needed) {
        ++step;
        return;
      }
      if (!scene)
        build(ecm);
      bool updated = false;
      for (auto &s : surfaces)
        updated |= s.update(ecm);
      if (updated)
        rtcCommitScene(scene);
      const auto us = std::chrono::duration_cast<std::chrono::microseconds>(info.simTime).count();
      std::ofstream out;
      if (!feed.empty()) {
        for (int k = 0; fs::exists(feed / "frame"); ++k) {
          if (k > 6000)
            throw std::runtime_error("No consumer");
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        out.open(feed / "pending", std::ios::binary);
        out << step << " " << us << " " << sim::worldPose(head, ecm) << "\n";
        if (!out)
          throw std::runtime_error("Cannot open frame output");
        if (step == 0 || std::getenv("EGO_GZ_PREVIEW")) {
          int scale = step == 0 ? 1 : 2;
          cv::Mat dirs(830 / scale, 1360 / scale, CV_32FC3);
          for (int y = 0; y < dirs.rows; y++)
            for (int x = 0; x < dirs.cols; x++)
              dirs.at<V>(y, x) = V((x * scale - 680.f) / 1100, (y * scale - 415.f) / 1100, 1.f);
          auto look = [&](V eye, V target, std::string name) {
            V fw = cv::normalize(target - eye), right = cv::normalize(fw.cross(V(0, 0, 1))),
              down = fw.cross(right);
            ignition::math::Matrix3d m(right[0], down[0], fw[0], right[1], down[1], fw[1], right[2],
                                       down[2], fw[2]);
            Pose pose({eye[0], eye[1], eye[2]}, ignition::math::Quaterniond(m));
            cv::Mat frame = trace(dirs, pose, true);
            if (step == 0)
              cv::imwrite((feed / name).string(), frame);
            if (std::getenv("EGO_GZ_PREVIEW")) {
              if (step == 0)
                cv::resize(frame, frame, cv::Size(680, 415), 0, 0, cv::INTER_AREA);
              out.write(reinterpret_cast<char *>(frame.data), frame.total() * 3);
            }
          };
          look(V(-1.15, -.405, 1.57), V(.24, 0, 1.19), "scene.png");
          const auto body = sim::worldPose(head, ecm);
          V center = origin(body) + rotation(body) * V(-.04, 0, 0);
          look(center + V(.18, -.155, .16), center, "head.png");
        }
      }
      for (auto &l : lens) {
        if (feed.empty() && !l.pub.HasConnections())
          continue;
        auto pose = sim::worldPose(l.id, ecm);
        cv::Mat image = trace(l.dirs, pose, false);
        if (!feed.empty())
          out.write(reinterpret_cast<char *>(image.data), image.total());
        if (l.pub.HasConnections()) {
          Image msg;
          msg.set_width(image.cols);
          msg.set_height(image.rows);
          msg.set_step(image.cols);
          msg.set_pixel_format_type(ignition::msgs::PixelFormatType::L_INT8);
          auto st = msg.mutable_header()->mutable_stamp();
          st->set_sec(us / 1000000);
          st->set_nsec(us % 1000000 * 1000);
          msg.set_data(image.data, image.total());
          l.pub.Publish(msg);
        }
      }
      if (!feed.empty()) {
        out.close();
        if (!out)
          throw std::runtime_error("Incomplete frame");
        fs::rename(feed / "pending", feed / "frame");
      }
      ++step;
    } catch (const std::exception &e) {
      failed = true;
      std::cerr << "EGO KB4 error: " << e.what() << "\n";
    }
  }
};
IGNITION_ADD_PLUGIN(EgoKB4, sim::System, sim::ISystemConfigure, sim::ISystemPreUpdate,
                    sim::ISystemPostUpdate)
