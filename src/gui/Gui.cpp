#include "gui.hpp"
#include "window/Window.hpp"
#include "application/Flags.hpp"
#include "simulation/SimulationParameters.h"
#include "simulation/backend/cpu/CPUBackendParameters.h"//"cpu/cpu_backend_parameters.h"
#include "simulation/backend/cuda/CUDABackendParameters.h"

#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_glfw.h>


Gui::Gui(Window& window, Flags& flags)
    : flags(flags)
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    // ImGuiIO& io = ImGui::GetIO();

    ImGui_ImplGlfw_InitForOpenGL(window.getNativeWindow(), true);
    ImGui_ImplOpenGL3_Init();
    // ImGui_ImplOpenGL3_Init("#version 330");
}

Gui::~Gui()
{
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

void Gui::beginFrame()
{
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void Gui::render()
{
    // Render ImGui
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void Gui::render(
    SimulationParameters& p,
    CpuBackendParameters& cpuParams,
    CudaBackendParameters& cudaParams
)
{
    beginFrame();
    
    showSimulationParameters(p);

    if (p.computeType== ComputeType::CPU)
        showCpuParameters(cpuParams);
    else
        showCudaParameters(cudaParams);

    render();
}

void Gui::showSimulationParameters(SimulationParameters& p)
{
    ImGui::Begin("Global Parameters");

    simParametersSliders(p);
    resetButton();
    typeButtons(p);
    dimensionButtons(p);
    computeTypeButtons(p);

    ImGui::End();
}

void Gui::showCpuParameters(CpuBackendParameters& cpuParams)
{   
    ImGui::Begin("CPU Parameters");

    ImGui::SliderFloat(
        "Gravitation constant",
        &cpuParams.G,
        0.0f,
        300.0f,
        "%.5f"
    );

    ImGui::SliderFloat(
        "Theta",
        &cpuParams.THETA,
        0.0f,
        300.0f,
        "%.5f"
    );

    ImGui::SliderFloat(
        "Grid Size",
        &cpuParams.gridSize,
        0.5f,
        100.0f,
        "%.5f"
    );

    ImGui::SliderFloat(
        "Coeff restitution",
        &cpuParams.restitutionCoeff,
        0.0f,
        1.0f,
        "%.5f"
    );

    ImGui::SliderInt(
        "PGS iterations",
        &cpuParams.pgsIterations,
        1,
        100
    );

    ImGui::End();
}

void Gui::showCudaParameters(CudaBackendParameters& cudaParams)
{   
    ImGui::Begin("CUDA Parameters");

    ImGui::SliderFloat(
        "Gravitation constant",
        &cudaParams.G,
        0.0f,
        300.0f,
        "%.5f"
    );

    ImGui::SliderFloat(
        "Cell Size",
        &cudaParams.cellSize,
        0.5f,
        100.0f,
        "%.5f"
    );

    ImGui::SliderInt(
        "Num iterations",
        &cudaParams.jacobiParameters.numIter,
        1,
        100
    );

    ImGui::SliderFloat(
        "Coeff restitution",
        &cudaParams.jacobiParameters.restitution,
        0.0f,
        1.0f,
        "%.5f"
    );

    if (ImGui::Button("Energy display"))
    {
        cudaParams.debugEnergy = !cudaParams.debugEnergy;
    }
    
    
    ImGui::End();
}

void Gui::simParametersSliders(SimulationParameters& p)
{
    flags.reset |= ImGui::SliderInt(
        "Bounds X",
        &p.bounds.x,
        50,
        10000
    );

    flags.reset |= ImGui::SliderInt(
        "Bounds Y",
        &p.bounds.y,
        50,
        10000
    );

    flags.reset |= ImGui::SliderInt(
        "Bounds Z",
        &p.bounds.z,
        50,
        10000
    );

    flags.updateParticles |= ImGui::SliderInt(
        "Number of particles",
        &p.count,
        0,
        50000
    );

    ImGui::SliderFloat(
        "Time step",
        &p.timeStep,
        0.0001f,
        0.005f,
        "%.5f"
    );

}

void Gui::resetButton()
{
    if (ImGui::Button("Reset"))
    {
        flags.reset = true;
    }
}

void Gui::typeButtons(SimulationParameters& p)
{
    ImGui::BeginDisabled(p.precision == Precision::Float);
    if (ImGui::Button("Float"))
    {
        p.precision = Precision::Float;
        flags.reset = true;
    }
    ImGui::EndDisabled();

    ImGui::SameLine();

    ImGui::BeginDisabled(p.precision == Precision::Double);
    if (ImGui::Button("Doube"))
    {
        p.precision = Precision::Double;
        flags.reset = true;
    }
    ImGui::EndDisabled();
}

void Gui::dimensionButtons(SimulationParameters& p)
{
    ImGui::BeginDisabled(p.dimension == Dimensions::D2);
    if (ImGui::Button("2D"))
    {
        p.dimension = Dimensions::D2;
        flags.reset = true;
    }
    ImGui::EndDisabled();

    ImGui::SameLine();

    ImGui::BeginDisabled(p.dimension == Dimensions::D3);
    if (ImGui::Button("3D"))
    {
        p.dimension = Dimensions::D3;
        flags.reset = true;
    }
    ImGui::EndDisabled();
}

void Gui::computeTypeButtons(SimulationParameters& p)
{
    ImGui::BeginDisabled(p.computeType == ComputeType::CPU);
    if (ImGui::Button("CPU"))
    {
        p.computeType = ComputeType::CPU;
        flags.switchBackend = true;
    }
    ImGui::EndDisabled();

    ImGui::SameLine();

    ImGui::BeginDisabled(p.computeType == ComputeType::CUDA);
    if (ImGui::Button("CUDA"))
    {
        p.computeType = ComputeType::CUDA;
        flags.switchBackend = true;
    }
    ImGui::EndDisabled();

}
// void Gui::typeInitButton(Flags& flags)
// {
    // ImGui::BeginDisabled(simulationSpeed == SimulationSpeed::X1);
    // ImGui::BeginDisabled(flags.type == InitTypes::Empty);
    // if (ImGui::Button("Empty"))
    // {
    //     flags.type = InitTypes::Empty;
    // }
    // ImGui::EndDisabled();

    // ImGui::SameLine();

    // ImGui::BeginDisabled(flags.type == InitTypes::GrayScott);
    // if (ImGui::Button("Gray-Scott"))
    // {
    //     flags.type = InitTypes::GrayScott;
    // }
    // ImGui::EndDisabled();

    // ImGui::SameLine();

    // ImGui::BeginDisabled(flags.type == InitTypes::MultipleSpots);
    // if (ImGui::Button("Multiple Spots"))
    // {
    //     flags.type = InitTypes::MultipleSpots;
    // }
    // ImGui::EndDisabled();
// }