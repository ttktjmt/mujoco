// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "studio/ux/interaction.h"

#include <array>

#include "testing/base/public/gunit.h"
#include <mujoco/mujoco.h>

namespace mujoco::studio {
namespace {

TEST(InteractionTest, PickSkinDoesNotCrashOnUninflatedSkin) {
  static constexpr char xml[] = R"(
  <mujoco>
    <worldbody>
      <body name="b0" pos="0 0 1"/>
    </worldbody>
    <deformable>
      <skin name="skin" vertex="0 0 1 1 0 1 0 1 1" face="0 1 2">
        <bone body="b0" bindpos="0 0 1" bindquat="1 0 0 0" vertid="0 1 2"
          vertweight="1 1 1"/>
      </skin>
    </deformable>
  </mujoco>
  )";
  std::array<char, 1024> error;
  mjSpec* spec = mj_parseXMLString(xml, nullptr, error.data(), error.size());
  ASSERT_NE(spec, nullptr) << error.data();
  mjModel* m = mj_compile(spec, nullptr);
  mj_deleteSpec(spec);
  ASSERT_NE(m, nullptr);
  mjData* d = mj_makeData(m);
  mj_forward(m, d);

  mjvCamera cam;
  mjv_defaultCamera(&cam);
  cam.lookat[0] = 0.33;
  cam.lookat[1] = 0.33;
  cam.lookat[2] = 1.0;
  cam.distance = 2.0;

  mjvOption opt;
  mjv_defaultOption(&opt);

  PickResult res = Pick(m, d, &cam, 0.5f, 0.5f, 1.0f, &opt);
  EXPECT_EQ(res.skin, 0);
  EXPECT_EQ(res.body, 1);

  mj_deleteData(d);
  mj_deleteModel(m);
}

TEST(InteractionTest, ViewCameraReinterpretsFovyAlongShorterAxisForFreeAndTrackingOnly) {
  static constexpr char kCamXml[] = R"(
  <mujoco>
    <visual>
      <global fovy="60"/>
    </visual>
    <worldbody>
      <geom size="1"/>
      <camera name="fovy_only" pos="0 0 3" mode="fixed" fovy="90"/>
      <camera name="ortho" pos="0 0 3" mode="fixed" projection="orthographic" fovy="4"/>
      <camera name="intrinsic" pos="0 0 3" mode="fixed"
              sensorsize="0.036 0.024" focal="0.05 0.05"/>
    </worldbody>
  </mujoco>
  )";
  std::array<char, 1024> error;
  mjSpec* spec = mj_parseXMLString(kCamXml, nullptr, error.data(), error.size());
  ASSERT_NE(spec, nullptr) << error.data();
  mjModel* model = mj_compile(spec, nullptr);
  mj_deleteSpec(spec);
  ASSERT_NE(model, nullptr);
  mjData* data = mj_makeData(model);
  mj_forward(model, data);

  mjvCamera cam;
  mjv_defaultFreeCamera(model, &cam);
  const mjrCamera base = mjv_camera2GLCamera(model, data, &cam);
  ASSERT_EQ(base.frustum_width, 0.0f);
  ASSERT_GT(base.frustum_top, 0.0f);

  // Landscape (> 1:1) and square (1:1): unchanged.
  const mjrCamera landscape = ViewCamera(model, data, &cam, 16.0f / 9.0f);
  EXPECT_FLOAT_EQ(landscape.frustum_top, base.frustum_top);
  EXPECT_FLOAT_EQ(landscape.frustum_bottom, base.frustum_bottom);

  const mjrCamera square = ViewCamera(model, data, &cam, 1.0f);
  EXPECT_FLOAT_EQ(square.frustum_top, base.frustum_top);
  EXPECT_FLOAT_EQ(square.frustum_bottom, base.frustum_bottom);

  // Portrait (< 1:1): vertical frustum expands by 1 / aspect so horizontal
  // halfwidth 0.5 * aspect * (top - bottom) equals base.frustum_top.
  constexpr float kPortraitAspect = 9.0f / 16.0f;
  const mjrCamera portrait = ViewCamera(model, data, &cam, kPortraitAspect);
  EXPECT_FLOAT_EQ(portrait.frustum_top, base.frustum_top / kPortraitAspect);
  EXPECT_FLOAT_EQ(portrait.frustum_bottom, base.frustum_bottom / kPortraitAspect);
  const float portrait_halfwidth =
      0.5f * kPortraitAspect * (portrait.frustum_top - portrait.frustum_bottom);
  EXPECT_NEAR(portrait_halfwidth, base.frustum_top, 1e-6f);

  // Tracking camera also expands in portrait.
  mjvCamera tracking_cam = cam;
  tracking_cam.type = mjCAMERA_TRACKING;
  tracking_cam.trackbodyid = 0;
  const mjrCamera tracking_portrait = ViewCamera(model, data, &tracking_cam, kPortraitAspect);
  EXPECT_FLOAT_EQ(tracking_portrait.frustum_top, base.frustum_top / kPortraitAspect);
  EXPECT_FLOAT_EQ(tracking_portrait.frustum_bottom, base.frustum_bottom / kPortraitAspect);

  // Orthographic free camera also expands vertically in portrait.
  model->vis.global.fovy = 4.0f;
  mjvCamera ortho_free = cam;
  ortho_free.orthographic = 1;
  const mjrCamera ortho_gl = ViewCamera(model, data, &ortho_free, 0.5f);
  EXPECT_FLOAT_EQ(ortho_gl.frustum_top, 4.0f);
  EXPECT_FLOAT_EQ(ortho_gl.frustum_bottom, -4.0f);

  // Fixed model cameras (fovy-only, orthographic, and intrinsic-calibrated)
  // are all left untouched in portrait so they match offscreen rendering.
  for (int cam_id = 0; cam_id < model->ncam; ++cam_id) {
    mjvCamera fixed_cam;
    mjv_defaultCamera(&fixed_cam);
    fixed_cam.type = mjCAMERA_FIXED;
    fixed_cam.fixedcamid = cam_id;
    const mjrCamera fixed_base = mjv_camera2GLCamera(model, data, &fixed_cam);
    const mjrCamera fixed_portrait = ViewCamera(model, data, &fixed_cam, 0.5f);
    EXPECT_FLOAT_EQ(fixed_portrait.frustum_top, fixed_base.frustum_top);
    EXPECT_FLOAT_EQ(fixed_portrait.frustum_bottom, fixed_base.frustum_bottom);
    EXPECT_FLOAT_EQ(fixed_portrait.frustum_width, fixed_base.frustum_width);
    EXPECT_FLOAT_EQ(fixed_portrait.frustum_center, fixed_base.frustum_center);
  }

  mj_deleteData(data);
  mj_deleteModel(model);
}

TEST(InteractionTest, PickWithViewCameraMatchesPortraitFovWhileMjvOverloadStaysStandard) {
  // Free/tracking camera at (0, 0, 2) looking along -z with fovy = 90 deg
  // (tan(45 deg) = 1). At z = 0 (distance 2):
  //   - 1:1 viewport covers x in [-2, 2], y in [-2, 2].
  //   - 0.5 portrait viewport with ViewCamera covers x in [-2, 2] (fovx = 90)
  //     and y in [-4, 4] (expanded vertical FOV).
  static constexpr char kXml[] = R"(
  <mujoco>
    <visual>
      <global fovy="90"/>
    </visual>
    <worldbody>
      <camera name="main" pos="0 0 2" fovy="90"/>
      <camera name="calibrated" pos="0 0 2" sensorsize="0.04 0.04" focal="0.02 0.02"/>
      <body name="origin_body" pos="0 0 0">
        <geom name="origin_geom" type="sphere" size="0.01"/>
      </body>
      <body name="right_edge" pos="1.8 0 0">
        <geom name="right_geom" type="sphere" size="0.1"/>
      </body>
      <body name="top_expanded" pos="0 3.2 0">
        <geom name="top_geom" type="sphere" size="0.1"/>
      </body>
    </worldbody>
  </mujoco>
  )";
  std::array<char, 1024> error;
  mjSpec* spec = mj_parseXMLString(kXml, nullptr, error.data(), error.size());
  ASSERT_NE(spec, nullptr) << error.data();
  mjModel* m = mj_compile(spec, nullptr);
  mj_deleteSpec(spec);
  ASSERT_NE(m, nullptr);
  mjData* d = mj_makeData(m);
  mj_forward(m, d);

  const int origin_body = mj_name2id(m, mjOBJ_BODY, "origin_body");
  const int right_body = mj_name2id(m, mjOBJ_BODY, "right_edge");
  const int top_body = mj_name2id(m, mjOBJ_BODY, "top_expanded");
  ASSERT_GT(origin_body, 0);
  ASSERT_GT(right_body, 0);
  ASSERT_GT(top_body, 0);

  // Free camera positioned at (0, 0, 2) looking along -z with right=+x, up=+y.
  mjvCamera cam;
  mjv_defaultFreeCamera(m, &cam);
  cam.lookat[0] = 0.0;
  cam.lookat[1] = 0.0;
  cam.lookat[2] = 0.0;
  cam.distance = 2.0;
  cam.azimuth = 90.0;
  cam.elevation = -90.0;

  mjvOption opt;
  mjv_defaultOption(&opt);

  // Normalized screen coords: x = (1.8 / 2.0 + 1) / 2 = 0.95;
  // y (top-down) for y_world = 3.2 in [-4, 4] is (1 - 3.2 / 4.0) / 2 = 0.1.
  const mjrCamera square_view = ViewCamera(m, d, &cam, 1.0f);
  EXPECT_EQ(Pick(m, d, square_view, 0.95f, 0.5f, 1.0f, &opt).body, right_body);
  EXPECT_EQ(Pick(m, d, square_view, 0.5f, 0.1f, 1.0f, &opt).body, -1);

  const mjrCamera portrait_view = ViewCamera(m, d, &cam, 0.5f);
  EXPECT_EQ(Pick(m, d, portrait_view, 0.95f, 0.5f, 0.5f, &opt).body, right_body);
  EXPECT_EQ(Pick(m, d, portrait_view, 0.5f, 0.1f, 0.5f, &opt).body, top_body);

  // The mjvCamera* overload does not implicitly apply portrait FOV so non-Studio
  // callers using unmodified mjv_camera2GLCamera keep matching their render.
  EXPECT_EQ(Pick(m, d, &cam, 0.95f, 0.5f, 0.5f, &opt).body, -1);
  EXPECT_EQ(Pick(m, d, &cam, 0.5f, 0.1f, 0.5f, &opt).body, -1);

  // Tracking camera with ViewCamera also expands in portrait.
  mjvCamera tracking_cam = cam;
  tracking_cam.type = mjCAMERA_TRACKING;
  tracking_cam.trackbodyid = origin_body;
  const mjrCamera tracking_view = ViewCamera(m, d, &tracking_cam, 0.5f);
  EXPECT_EQ(Pick(m, d, tracking_view, 0.95f, 0.5f, 0.5f, &opt).body, right_body);
  EXPECT_EQ(Pick(m, d, tracking_view, 0.5f, 0.1f, 0.5f, &opt).body, top_body);

  // Orthographic free camera with ViewCamera also expands in portrait.
  m->vis.global.fovy = 4.0f;
  mjvCamera ortho_free = cam;
  ortho_free.orthographic = 1;
  const mjrCamera ortho_view = ViewCamera(m, d, &ortho_free, 0.5f);
  EXPECT_EQ(Pick(m, d, ortho_view, 0.95f, 0.5f, 0.5f, &opt).body, right_body);
  EXPECT_EQ(Pick(m, d, ortho_view, 0.5f, 0.1f, 0.5f, &opt).body, top_body);

  // Fixed model cameras (both fovy-only and intrinsic-calibrated) keep their
  // standard frustums in portrait.
  mjvCamera fixed_cam;
  mjv_defaultCamera(&fixed_cam);
  fixed_cam.type = mjCAMERA_FIXED;
  fixed_cam.fixedcamid = 0;
  const mjrCamera fixed_view = ViewCamera(m, d, &fixed_cam, 0.5f);
  EXPECT_EQ(Pick(m, d, fixed_view, 0.95f, 0.5f, 0.5f, &opt).body, -1);
  EXPECT_EQ(Pick(m, d, fixed_view, 0.5f, 0.1f, 0.5f, &opt).body, -1);

  fixed_cam.fixedcamid = 1;
  const mjrCamera calibrated_view = ViewCamera(m, d, &fixed_cam, 0.5f);
  EXPECT_EQ(Pick(m, d, calibrated_view, 0.95f, 0.5f, 0.5f, &opt).body, right_body);
  EXPECT_EQ(Pick(m, d, calibrated_view, 0.5f, 0.1f, 0.5f, &opt).body, -1);

  mj_deleteData(d);
  mj_deleteModel(m);
}

TEST(InteractionTest, MovePerturbScalesVerticalDragAndIsotropicRotationInPortrait) {
  // Free/tracking camera at (0, -2, 0) looking along +y with fovy = 90 deg.
  // At y = 0 (depth 2): horizontal world span in 0.5 portrait is 4.0 and
  // vertical world span is 8.0.
  static constexpr char kXml[] = R"(
  <mujoco>
    <visual>
      <global fovy="90"/>
    </visual>
    <worldbody>
      <camera name="front" pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="90"/>
      <camera name="calibrated" pos="0 -2 0" xyaxes="1 0 0 0 0 1"
              sensorsize="0.04 0.04" focal="0.02 0.02"/>
      <camera name="ortho" pos="0 -2 0" xyaxes="1 0 0 0 0 1"
              projection="orthographic" fovy="4"/>
      <body name="box" pos="0 0 0">
        <freejoint/>
        <geom type="sphere" size="0.1"/>
      </body>
    </worldbody>
  </mujoco>
  )";
  std::array<char, 1024> error;
  mjSpec* spec = mj_parseXMLString(kXml, nullptr, error.data(), error.size());
  ASSERT_NE(spec, nullptr) << error.data();
  mjModel* m = mj_compile(spec, nullptr);
  mj_deleteSpec(spec);
  ASSERT_NE(m, nullptr);
  mjData* d = mj_makeData(m);
  mj_forward(m, d);

  // Free camera at (0, -2, 0) looking along +y with right=+x, up=+z.
  mjvCamera cam;
  mjv_defaultFreeCamera(m, &cam);
  cam.lookat[0] = 0.0;
  cam.lookat[1] = 0.0;
  cam.lookat[2] = 0.0;
  cam.distance = 2.0;
  cam.azimuth = 90.0;
  cam.elevation = 0.0;

  // Equal 20-pixel drag in a 200x400 portrait viewport (dx = 0.1, dy = -0.05)
  // produces equal world displacement (0.4 m) horizontally and vertically.
  mjvPerturb pert;
  mjv_defaultPerturb(&pert);
  pert.select = 1;
  InitPerturb(m, d, &cam, &pert, mjPERT_TRANSLATE);
  MovePerturb(m, d, &cam, &pert, mjMOUSE_MOVE_V, 0.1, -0.05, 0.5f);
  EXPECT_NEAR(pert.refpos[0], 0.4, 1e-5);
  EXPECT_NEAR(pert.refpos[1], 0.0, 1e-5);
  EXPECT_NEAR(pert.refpos[2], 0.4, 1e-5);

  // Equal 20-pixel horizontal vs vertical rotation drag in 200x400 portrait
  // produces identical rotation angle and an unskewed 45-deg axis.
  mjvPerturb rot_h;
  mjv_defaultPerturb(&rot_h);
  rot_h.select = 1;
  InitPerturb(m, d, &cam, &rot_h, mjPERT_ROTATE);
  MovePerturb(m, d, &cam, &rot_h, mjMOUSE_ROTATE_V, 0.1, 0.0, 0.5f);

  mjvPerturb rot_v;
  mjv_defaultPerturb(&rot_v);
  rot_v.select = 1;
  InitPerturb(m, d, &cam, &rot_v, mjPERT_ROTATE);
  MovePerturb(m, d, &cam, &rot_v, mjMOUSE_ROTATE_V, 0.0, 0.05, 0.5f);
  EXPECT_NEAR(rot_h.refquat[0], rot_v.refquat[0], 1e-6);

  mjvPerturb rot_diag;
  mjv_defaultPerturb(&rot_diag);
  rot_diag.select = 1;
  InitPerturb(m, d, &cam, &rot_diag, mjPERT_ROTATE);
  MovePerturb(m, d, &cam, &rot_diag, mjMOUSE_ROTATE_V, 0.1, 0.05, 0.5f);
  EXPECT_NEAR(rot_diag.refquat[1], rot_diag.refquat[3], 1e-6);

  // Tracking camera also scales vertical perturbation in portrait.
  mjvCamera tracking_cam = cam;
  tracking_cam.type = mjCAMERA_TRACKING;
  tracking_cam.trackbodyid = 1;
  mjvPerturb track_pert;
  mjv_defaultPerturb(&track_pert);
  track_pert.select = 1;
  InitPerturb(m, d, &tracking_cam, &track_pert, mjPERT_TRANSLATE);
  MovePerturb(m, d, &tracking_cam, &track_pert, mjMOUSE_MOVE_V, 0.1, -0.05, 0.5f);
  EXPECT_NEAR(track_pert.refpos[0], 0.4, 1e-5);
  EXPECT_NEAR(track_pert.refpos[2], 0.4, 1e-5);

  // Fixed model cameras (both fovy-only and intrinsic-calibrated) leave
  // vertical perturbation unscaled in portrait. Horizontally, the fovy-only
  // camera's width follows the 0.5 aspect ratio, while the calibrated camera's
  // frustum width is explicit.
  mjvCamera fixed_cam;
  mjv_defaultCamera(&fixed_cam);
  fixed_cam.type = mjCAMERA_FIXED;
  for (int cam_id : {0, 1}) {
    fixed_cam.fixedcamid = cam_id;
    mjvPerturb fixed_pert;
    mjv_defaultPerturb(&fixed_pert);
    fixed_pert.select = 1;
    InitPerturb(m, d, &fixed_cam, &fixed_pert, mjPERT_TRANSLATE);
    MovePerturb(m, d, &fixed_cam, &fixed_pert, mjMOUSE_MOVE_V, 0.1, -0.1, 0.5f);
    const mjtNum width_scale = cam_id == 0 ? 0.5 : 1.0;
    EXPECT_NEAR(fixed_pert.refpos[0], width_scale * fixed_pert.refpos[2], 1e-5);
  }

  // MoveCamera scales vertical planar pan in portrait.
  mjvCamera free_cam;
  mjv_defaultFreeCamera(m, &free_cam);
  mjvCamera expected_cam = free_cam;
  MoveCamera(m, d, &free_cam, CameraMotion::PLANAR_MOVE_V, 0.1, 0.2, 0.5f);
  mjv_moveCamera(m, mjMOUSE_MOVE_V, 0.1, 0.4, &expected_cam);
  EXPECT_NEAR(free_cam.lookat[0], expected_cam.lookat[0], 1e-6);
  EXPECT_NEAR(free_cam.lookat[1], expected_cam.lookat[1], 1e-6);
  EXPECT_NEAR(free_cam.lookat[2], expected_cam.lookat[2], 1e-6);

  mj_deleteData(d);
  mj_deleteModel(m);
}

TEST(InteractionTest, MovePerturbTracksCursorAndRotatesIsotropicallyInLandscape) {
  // Free camera at (0, -2, 0) looking along +y with fovy = 90 deg. At y = 0
  // (depth 2), a 400x200 landscape viewport spans 8.0 horizontally and 4.0
  // vertically, so a 20-pixel drag is 0.4 m along either axis.
  static constexpr char kXml[] = R"(
  <mujoco>
    <visual>
      <global fovy="90"/>
    </visual>
    <worldbody>
      <body name="box" pos="0 0 0">
        <freejoint/>
        <geom type="sphere" size="0.1"/>
      </body>
    </worldbody>
  </mujoco>
  )";
  std::array<char, 1024> error;
  mjSpec* spec = mj_parseXMLString(kXml, nullptr, error.data(), error.size());
  ASSERT_NE(spec, nullptr) << error.data();
  mjModel* m = mj_compile(spec, nullptr);
  mj_deleteSpec(spec);
  ASSERT_NE(m, nullptr);
  mjData* d = mj_makeData(m);
  mj_forward(m, d);

  mjvCamera cam;
  mjv_defaultFreeCamera(m, &cam);
  cam.lookat[0] = 0.0;
  cam.lookat[1] = 0.0;
  cam.lookat[2] = 0.0;
  cam.distance = 2.0;
  cam.azimuth = 90.0;
  cam.elevation = 0.0;

  // 20 pixels right and 20 pixels up in 400x200: dx = 0.05, dy = -0.1.
  mjvPerturb pert;
  mjv_defaultPerturb(&pert);
  pert.select = 1;
  InitPerturb(m, d, &cam, &pert, mjPERT_TRANSLATE);
  MovePerturb(m, d, &cam, &pert, mjMOUSE_MOVE_V, 0.05, -0.1, 2.0f);
  EXPECT_NEAR(pert.refpos[0], 0.4, 1e-5);
  EXPECT_NEAR(pert.refpos[1], 0.0, 1e-5);
  EXPECT_NEAR(pert.refpos[2], 0.4, 1e-5);

  // Equal 20-pixel horizontal and vertical rotation drags rotate equally, and
  // a diagonal drag rotates about an unskewed 45-deg axis.
  mjvPerturb rot_h;
  mjv_defaultPerturb(&rot_h);
  rot_h.select = 1;
  InitPerturb(m, d, &cam, &rot_h, mjPERT_ROTATE);
  MovePerturb(m, d, &cam, &rot_h, mjMOUSE_ROTATE_V, 0.05, 0.0, 2.0f);

  mjvPerturb rot_v;
  mjv_defaultPerturb(&rot_v);
  rot_v.select = 1;
  InitPerturb(m, d, &cam, &rot_v, mjPERT_ROTATE);
  MovePerturb(m, d, &cam, &rot_v, mjMOUSE_ROTATE_V, 0.0, 0.1, 2.0f);
  EXPECT_NEAR(rot_h.refquat[0], rot_v.refquat[0], 1e-6);

  mjvPerturb rot_diag;
  mjv_defaultPerturb(&rot_diag);
  rot_diag.select = 1;
  InitPerturb(m, d, &cam, &rot_diag, mjPERT_ROTATE);
  MovePerturb(m, d, &cam, &rot_diag, mjMOUSE_ROTATE_V, 0.05, 0.1, 2.0f);
  EXPECT_NEAR(rot_diag.refquat[1], rot_diag.refquat[3], 1e-6);

  // MoveCamera's planar pan widens dx the same way.
  mjvCamera free_cam;
  mjv_defaultFreeCamera(m, &free_cam);
  mjvCamera expected_cam = free_cam;
  MoveCamera(m, d, &free_cam, CameraMotion::PLANAR_MOVE_V, 0.05, 0.1, 2.0f);
  mjv_moveCamera(m, mjMOUSE_MOVE_V, 0.1, 0.1, &expected_cam);
  EXPECT_NEAR(free_cam.lookat[0], expected_cam.lookat[0], 1e-6);
  EXPECT_NEAR(free_cam.lookat[1], expected_cam.lookat[1], 1e-6);
  EXPECT_NEAR(free_cam.lookat[2], expected_cam.lookat[2], 1e-6);

  mj_deleteData(d);
  mj_deleteModel(m);
}

// Projects `point` with `camera` into a viewport of the given aspect ratio,
// normalized with a top-left origin (the inverse of the pick ray).
void ProjectToViewport(const mjrCamera& camera, float aspect_ratio, const mjtNum point[3],
                       mjtNum* x, mjtNum* y) {
  const mjtNum pos[3] = {camera.pos[0], camera.pos[1], camera.pos[2]};
  const mjtNum forward[3] = {camera.forward[0], camera.forward[1], camera.forward[2]};
  const mjtNum up[3] = {camera.up[0], camera.up[1], camera.up[2]};
  mjtNum right[3], dif[3];
  mju_cross(right, forward, up);
  mju_sub3(dif, point, pos);
  const mjtNum depth = mju_dot3(dif, forward);
  const mjtNum u = mju_dot3(dif, right) * camera.frustum_near / depth;
  const mjtNum v = mju_dot3(dif, up) * camera.frustum_near / depth;
  const mjtNum height = camera.frustum_top - camera.frustum_bottom;
  const mjtNum half_width =
      camera.frustum_width ? camera.frustum_width : 0.5 * aspect_ratio * height;
  *x = ((u - camera.frustum_center) / half_width + 1) / 2;
  *y = 1 - (v - camera.frustum_bottom) / height;
}

class DragPerturbTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static constexpr char kXml[] = R"(
    <mujoco>
      <visual>
        <global fovy="45"/>
      </visual>
      <worldbody>
        <body name="box" pos="0 0 0.5">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>
    )";
    std::array<char, 1024> error;
    mjSpec* spec = mj_parseXMLString(kXml, nullptr, error.data(), error.size());
    ASSERT_NE(spec, nullptr) << error.data();
    m_ = mj_compile(spec, nullptr);
    mj_deleteSpec(spec);
    ASSERT_NE(m_, nullptr);
    d_ = mj_makeData(m_);
    mj_forward(m_, d_);

    mjv_defaultFreeCamera(m_, &cam_);
    cam_.lookat[0] = 0.0;
    cam_.lookat[1] = 0.0;
    cam_.lookat[2] = 0.5;
    cam_.distance = 2.0;
    cam_.azimuth = 90.0;
  }

  void TearDown() override {
    mj_deleteData(d_);
    mj_deleteModel(m_);
  }

  mjvPerturb Grab(mjtPertBit active) {
    mjvPerturb pert;
    mjv_defaultPerturb(&pert);
    pert.select = 1;
    InitPerturb(m_, d_, &cam_, &pert, active);
    return pert;
  }

  mjModel* m_ = nullptr;
  mjData* d_ = nullptr;
  mjvCamera cam_;
};

TEST_F(DragPerturbTest, TracksCursorWhenLookingDown) {
  // Looking down at 60 deg, MovePerturb covers only half of a vertical drag.
  cam_.elevation = -60.0;
  const float aspect_ratio = 1.6f;
  const mjrCamera view = ViewCamera(m_, d_, &cam_, aspect_ratio);
  const mjtNum forward[3] = {view.forward[0], view.forward[1], view.forward[2]};
  const struct {
    DragPlane plane;
    mjtMouse action;  // MovePerturb's motion on the horizontal or vertical plane.
    const char* name;
  } drags[] = {
      {DragPlane::SCREEN, mjMOUSE_MOVE_V, "SCREEN"},
      {DragPlane::HORIZONTAL, mjMOUSE_MOVE_H, "HORIZONTAL"},
      {DragPlane::VERTICAL, mjMOUSE_MOVE_V, "VERTICAL"},
  };
  for (const auto& drag : drags) {
    SCOPED_TRACE(drag.name);
    mjvPerturb pert = Grab(mjPERT_TRANSLATE);
    const mjtNum start[3] = {pert.refselpos[0], pert.refselpos[1], pert.refselpos[2]};
    mjtNum x, y;
    ProjectToViewport(view, aspect_ratio, pert.refselpos, &x, &y);

    mjvPerturb relative = pert;
    const mjtNum dx = 0.02, dy = -0.015;
    for (int i = 0; i < 10; i++) {
      x += dx;
      y += dy;
      DragPerturb(m_, d_, &cam_, &pert, drag.plane, x, y, dx, dy, aspect_ratio);
      MovePerturb(m_, d_, &cam_, &relative, drag.action, dx, dy, aspect_ratio);

      mjtNum px, py;
      ProjectToViewport(view, aspect_ratio, pert.refselpos, &px, &py);
      EXPECT_NEAR(px, x, 1e-5);
      EXPECT_NEAR(py, y, 1e-5);
    }

    // The reference point stays on the drag plane and moves the body frame.
    mjtNum moved[3];
    mju_sub3(moved, pert.refselpos, start);
    if (drag.plane == DragPlane::SCREEN) {
      EXPECT_NEAR(mju_dot3(moved, forward), 0, 1e-5);
    } else if (drag.plane == DragPlane::HORIZONTAL) {
      EXPECT_NEAR(moved[2], 0, 1e-5);
    } else {
      const mjtNum heading[3] = {forward[0], forward[1], 0};
      EXPECT_NEAR(mju_dot3(moved, heading), 0, 1e-5);
    }
    EXPECT_NEAR(pert.refpos[0] - d_->xipos[3], moved[0], 1e-5);

    // MovePerturb's relative motion falls behind the 0.15 vertical drag: by
    // 0.066 on the vertical plane and by 0.028 on the horizontal plane.
    mjtNum rx, ry;
    ProjectToViewport(view, aspect_ratio, relative.refselpos, &rx, &ry);
    EXPECT_GT(mju_abs(ry - y), drag.action == mjMOUSE_MOVE_V ? 0.05 : 0.02);
  }
}

TEST_F(DragPerturbTest, ScreenParallelDragTracksCursorAtAnyElevation) {
  // Looking straight down or nearly so, starting away from the body. The
  // reference point moves with the cursor at a constant depth.
  const float aspect_ratio = 1.6f;
  for (mjtNum elevation : {-80.0, -89.0, -90.0}) {
    SCOPED_TRACE(elevation);
    cam_.elevation = elevation;
    const mjrCamera view = ViewCamera(m_, d_, &cam_, aspect_ratio);
    const mjtNum camera_pos[3] = {view.pos[0], view.pos[1], view.pos[2]};
    const mjtNum forward[3] = {view.forward[0], view.forward[1], view.forward[2]};
    mjvPerturb pert = Grab(mjPERT_TRANSLATE);
    mjtNum dif[3];
    mju_sub3(dif, pert.refselpos, camera_pos);
    const mjtNum depth = mju_dot3(dif, forward);
    mjtNum px0, py0;
    ProjectToViewport(view, aspect_ratio, pert.refselpos, &px0, &py0);

    mjtNum x = 0.3, y = 0.7;
    const mjtNum x0 = x, y0 = y;
    const mjtNum dx = 0.01, dy = -0.02;
    for (int i = 0; i < 10; i++) {
      x += dx;
      y += dy;
      DragPerturb(m_, d_, &cam_, &pert, DragPlane::SCREEN, x, y, dx, dy, aspect_ratio);

      mjtNum px, py;
      ProjectToViewport(view, aspect_ratio, pert.refselpos, &px, &py);
      EXPECT_NEAR(px - px0, x - x0, 1e-5);
      EXPECT_NEAR(py - py0, y - y0, 1e-5);
      mju_sub3(dif, pert.refselpos, camera_pos);
      EXPECT_NEAR(mju_dot3(dif, forward), depth, 1e-5);
    }
  }
}

TEST_F(DragPerturbTest, CapsHorizontalDragOnShallowPlane) {
  // Looking 10 deg down, tracking the cursor on the horizontal plane would move
  // the reference point 2.6 m for a drag of 0.12 of the view height.
  cam_.elevation = -10.0;
  const float aspect_ratio = 1.6f;
  const mjrCamera view = ViewCamera(m_, d_, &cam_, aspect_ratio);
  mjvPerturb pert = Grab(mjPERT_TRANSLATE);
  mjvPerturb relative = pert;
  const mjtNum start[3] = {pert.refselpos[0], pert.refselpos[1], pert.refselpos[2]};
  mjtNum x, y;
  ProjectToViewport(view, aspect_ratio, pert.refselpos, &x, &y);

  const mjtNum dy = -0.005;
  for (int i = 0; i < 24; i++) {
    y += dy;
    DragPerturb(m_, d_, &cam_, &pert, DragPlane::HORIZONTAL, x, y, 0, dy, aspect_ratio);
    MovePerturb(m_, d_, &cam_, &relative, mjMOUSE_MOVE_H, 0, dy, aspect_ratio);
  }

  // Every step is capped and stays on the horizontal plane.
  mjtNum moved[3], relative_moved[3];
  mju_sub3(moved, pert.refselpos, start);
  mju_sub3(relative_moved, relative.refselpos, start);
  EXPECT_NEAR(mju_norm3(moved), 4 * mju_norm3(relative_moved), 1e-5);
  EXPECT_NEAR(moved[2], 0, 1e-5);

  // On screen, it lags the cursor, but less than MovePerturb.
  mjtNum px, py, rx, ry;
  ProjectToViewport(view, aspect_ratio, pert.refselpos, &px, &py);
  ProjectToViewport(view, aspect_ratio, relative.refselpos, &rx, &ry);
  EXPECT_GT(py, y);
  EXPECT_LT(py, ry);
}

TEST_F(DragPerturbTest, CapsVerticalDragWhenLookingSteeplyDown) {
  // Looking 80 deg down, tracking the cursor on the vertical plane would move
  // the reference point 2.6 m for a drag of 0.12 of the view height.
  cam_.elevation = -80.0;
  const float aspect_ratio = 1.6f;
  const mjrCamera view = ViewCamera(m_, d_, &cam_, aspect_ratio);
  mjvPerturb pert = Grab(mjPERT_TRANSLATE);
  mjvPerturb relative = pert;
  const mjtNum start[3] = {pert.refselpos[0], pert.refselpos[1], pert.refselpos[2]};
  mjtNum x, y;
  ProjectToViewport(view, aspect_ratio, pert.refselpos, &x, &y);

  const mjtNum dy = 0.005;
  for (int i = 0; i < 24; i++) {
    y += dy;
    DragPerturb(m_, d_, &cam_, &pert, DragPlane::VERTICAL, x, y, 0, dy, aspect_ratio);
    MovePerturb(m_, d_, &cam_, &relative, mjMOUSE_MOVE_V, 0, dy, aspect_ratio);
  }

  // Every step is capped and stays on the vertical plane facing the camera,
  // which looks along +y.
  mjtNum moved[3], relative_moved[3];
  mju_sub3(moved, pert.refselpos, start);
  mju_sub3(relative_moved, relative.refselpos, start);
  EXPECT_NEAR(mju_norm3(moved), 4 * mju_norm3(relative_moved), 1e-5);
  EXPECT_NEAR(moved[1], 0, 1e-5);

  // On screen, it lags the cursor, but less than MovePerturb.
  mjtNum px, py, rx, ry;
  ProjectToViewport(view, aspect_ratio, pert.refselpos, &px, &py);
  ProjectToViewport(view, aspect_ratio, relative.refselpos, &rx, &ry);
  EXPECT_LT(py, y);
  EXPECT_GT(py, ry);
}

TEST_F(DragPerturbTest, FallsBackToRelativeMotionOnEdgeOnPlanes) {
  const float aspect_ratio = 1.6f;
  auto expect_relative = [&](DragPlane plane, mjtMouse action, mjtNum x, mjtNum y, mjtNum dx,
                             mjtNum dy) {
    mjvPerturb pert = Grab(mjPERT_TRANSLATE);
    mjvPerturb relative = pert;
    DragPerturb(m_, d_, &cam_, &pert, plane, x, y, dx, dy, aspect_ratio);
    MovePerturb(m_, d_, &cam_, &relative, action, dx, dy, aspect_ratio);
    for (int i = 0; i < 3; i++) {
      EXPECT_EQ(pert.refselpos[i], relative.refselpos[i]);
      EXPECT_EQ(pert.refpos[i], relative.refpos[i]);
    }
  };

  // Looking level, the horizontal plane is seen edge-on.
  cam_.elevation = 0.0;
  expect_relative(DragPlane::HORIZONTAL, mjMOUSE_MOVE_H, 0.6, 0.6, 0.05, -0.05);

  // Looking almost level, the cursor near the top of the view points above
  // the horizon and misses the horizontal plane below the camera.
  cam_.elevation = -10.0;
  expect_relative(DragPlane::HORIZONTAL, mjMOUSE_MOVE_H, 0.5, 0.02, 0.0, -0.01);

  // Looking straight down, the vertical plane is seen edge-on.
  cam_.elevation = -90.0;
  expect_relative(DragPlane::VERTICAL, mjMOUSE_MOVE_V, 0.6, 0.6, 0.05, -0.05);
}

}  // namespace
}  // namespace mujoco::studio
