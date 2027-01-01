// Instrumented test tank for run.sh. The arbitrary coefficients are a numerical
// fixture, not a hull fit. Only the audit log receives exact position samples.
#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/Contact.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/physics.hh>
#include <json/json.h>
#include <stdexcept>
#include <unistd.h>
#include <vector>
using V = ignition::math::Vector3d;
using Clock = std::chrono::steady_clock;
namespace gazebo {
struct Hull {
  physics::LinkPtr link;
  double request[2]{}, force[2]{};
};
class OfflineTank : public WorldPlugin {
  physics::WorldPtr world;
  physics::ContactManager *contacts;
  std::vector<Hull> hulls;
  event::ConnectionPtr begin, end;
  std::ofstream log;
  int sock = -1, step = 0, exchanges = 0, impact = 0;
  Clock::time_point start;
  static double q(double x) { return std::round(100 * x) * 0.01; }
  static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
  }
  void sense() {
    for (size_t i = 0; i < hulls.size(); ++i) {
      auto &h = hulls[i];
      auto p = h.link->WorldPose();
      auto v = h.link->WorldLinearVel();
      Json::Value m;
      m["id"] = int(i);
      m["tick"] = step;
      m["east_m"] = q(p.Pos().X());
      m["north_m"] = q(p.Pos().Y());
      m["yaw_rad"] = q(p.Rot().Yaw());
      m["sog_mps"] = q(std::hypot(v.X(), v.Y()));
      std::string s = Json::FastWriter().write(m);
      auto t0 = Clock::now();
      if (send(sock, s.data(), s.size(), 0) < 0)
        throw std::runtime_error("offline send");
      char b[1024];
      int len = recv(sock, b, sizeof b, 0);
      Json::Value c;
      if (len <= 0 || !Json::Reader().parse(b, b + len, c) ||
          !c["tick"].isInt() || !c["id"].isInt() || !c["port"].isNumeric() ||
          !c["starboard"].isNumeric() || !std::isfinite(c["port"].asDouble()) ||
          !std::isfinite(c["starboard"].asDouble()) ||
          c["tick"].asInt() != step || c["id"].asInt() != int(i))
        throw std::runtime_error("offline reply");
      ++exchanges;
      h.request[0] = std::clamp(c["port"].asDouble(), -1., 1.);
      h.request[1] = std::clamp(c["starboard"].asDouble(), -1., 1.);
      log << "S " << step << " " << i << " " << p.Pos().X() << " "
          << p.Pos().Y() << " " << p.Pos().Z() << " " << p.Rot().Yaw() << " "
          << h.request[0] << " " << h.request[1] << " " << elapsed(t0) * 1e6
          << "\n";
    }
  }
  void before() {
    if (impact)
      return;
    if (step == 0)
      start = Clock::now();
    // ODE integrates at 500 Hz. A software controller samples at 10 Hz.
    if (step % 50 == 0)
      sense();
    for (auto &h : hulls) {
      auto a = h.link;
      auto p = a->WorldPose();
      auto R = p.Rot();
      V v = R.RotateVectorReverse(a->WorldLinearVel() - V(.03, .02, 0));
      V w = a->RelativeAngularVel();
      // Four clipped hydrostatic supports plus vertical point damping.
      for (double x : {-.23, .23})
        for (double y : {-.11, .11}) {
          V r = R.RotateVector(V(x, y, 0));
          V pos = p.Pos() + r;
          double sea =
              .003 * std::sin(2. * pos.X() + pos.Y() - 3. * step * .002);
          double dz =
              a->WorldLinearVel().Z() + a->WorldAngularVel().Cross(r).Z();
          double b = std::clamp(
              8. * 9.81 / 4. + 490. * (sea - pos.Z()) - 36. * dz, 0., 42.);
          a->AddForceAtWorldPosition(V(0, 0, b), pos);
        }
      a->AddRelativeForce(V(-(5. + 5. * std::abs(v.X())) * v.X(),
                            -(12. + 9. * std::abs(v.Y())) * v.Y(), 0));
      a->AddRelativeTorque(
          V(-.35 * w.X(), -.8 * w.Y(), -(.85 + .14 * std::abs(w.Z())) * w.Z()));
      a->AddForce(V(0, .08, 0)); // constant lateral load in world axes
      for (int j = 0; j < 2; ++j) {
        double u = h.request[j];
        double demand = std::abs(u) < .04 ? 0. : 8. * u;
        h.force[j] += (1. - std::exp(-.002 / .15)) * (demand - h.force[j]);
        // Gazebo takes a world force and a link-local application point.
        a->AddForceAtRelativePosition(R.RotateVector(V(h.force[j], 0, 0)),
                                      V(-.29, j ? -.11 : .11, 0));
      }
    }
  }
  void after() {
    ++step;
    if (impact)
      return;
    if (contacts->GetContactCount()) {
      impact = step;
      auto *c = contacts->GetContact(0);
      log << "CONTACT " << step << " " << c->collision1->GetScopedName() << " "
          << c->collision2->GetScopedName() << "\n";
    }
    if (impact || step == 4000) {
      log << "END " << step << " " << exchanges << " " << elapsed(start);
      for (auto &h : hulls)
        log << " " << h.link->WorldPose().Pos().X();
      log << std::endl;
      // Let the recorder disconnect before the server tears down ROS plugins.
      world->SetPaused(true);
    }
  }

public:
  void Load(physics::WorldPtr w, sdf::ElementPtr cfg) override {
    const char *trace = std::getenv("OFFLINE_TRACE");
    if (!trace || !cfg->HasElement("count"))
      throw std::runtime_error("missing tank configuration");
    world = w;
    log.open(trace);
    if (!log)
      throw std::runtime_error("invalid trace file");
    contacts = w->Physics()->GetContactManager();
    contacts->SetNeverDropContacts(true);
    for (int i = 0; i < cfg->Get<int>("count"); ++i)
      hulls.push_back(
          {w->ModelByName("h" + std::to_string(i))->GetLink("hull")});
    sock = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(37421);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    timeval tv{1, 0};
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (connect(sock, (sockaddr *)&addr, sizeof addr))
      throw std::runtime_error("loopback only");
    begin = event::Events::ConnectWorldUpdateBegin(
        [this](const common::UpdateInfo &) { before(); });
    end = event::Events::ConnectWorldUpdateEnd([this] { after(); });
  }
  ~OfflineTank() override {
    if (sock >= 0)
      close(sock);
  }
};
GZ_REGISTER_WORLD_PLUGIN(OfflineTank)
} // namespace gazebo
