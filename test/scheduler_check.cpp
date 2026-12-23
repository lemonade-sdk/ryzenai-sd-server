#include "scheduler.h"
#include <stdexcept>
#include <iostream>

using namespace sd_npu;

static void close_to(float actual, float expected, float tolerance = .0001f) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        std::cerr << actual << " != " << expected << std::endl;
        throw std::runtime_error("scheduler mismatch");
    }
}

int main() {
    // Reference: diffusers EDMDPMSolverMultistepScheduler, four steps,
    // Playground v2.5 config, noise=0.25, epsilon=i*0.11-0.15.
    auto edm = create_scheduler(SchedulerType::EDM_DPM_SOLVER_PP);
    const float expected[] = {2.36579347f, .14265388f, .20167363f, .20203041f};
    const float scaled[] = {.2500f, .2430f, .2079f, .4033f};
    for (int generation = 0; generation < 2; ++generation) {
        edm->set_timesteps(4);
        close_to(edm->timesteps().front(), 1.095507f);
        close_to(edm->timesteps().back(), -1.553652f);
        std::vector<float> sample{.25f};
        edm->scale_initial_latents(sample);
        for (int i = 0; i < 4; ++i) {
            auto input = sample;
            edm->scale_model_input(input, i);
            close_to(input.front(), scaled[i]);
            edm->step({i * .11f - .15f}, i, sample);
            close_to(sample.front(), expected[i]);
        }
    }
    FlowMatchEulerScheduler schnell(1.f);
    FlowMatchEulerScheduler sd3(3.f, 1000, true);
    schnell.set_timesteps(4);
    sd3.set_timesteps(4);
    // FLUX explicit sigmas; SD3 diffusers training endpoints, shift=3.
    const float sd3_sigmas[] = {1.f, .8576923f, .6021506f, .0089286f, 0.f};
    for (int i = 0; i <= 4; ++i) {
        close_to(schnell.sigmas()[i], 1.f - i * .25f);
        close_to(sd3.sigmas()[i], sd3_sigmas[i]);
    }
    std::cout << "Scheduler checks passed\n";
}
