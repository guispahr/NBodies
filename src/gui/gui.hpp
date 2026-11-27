#ifndef GUI_HPP
#define GUI_HPP

class Window;
struct SimulationParameters;
struct CpuBackendParameters;
struct CudaBackendParameters;
struct Flags;

class Gui {
public:
    explicit Gui(Window& window, Flags& flags);
    ~Gui();

    void beginFrame();
    void render();
    void render(
        SimulationParameters& p,
        CpuBackendParameters& cpuParams,
        CudaBackendParameters& cudaParams
    );

private:
    Flags& flags;

private:

    void showSimulationParameters(SimulationParameters& p);
    void showCpuParameters(CpuBackendParameters& cpuParams);
    void showCudaParameters(CudaBackendParameters& cudaParams);

    void simParametersSliders(SimulationParameters& p);
    void resetButton();
    void typeButtons(SimulationParameters& p);
    void dimensionButtons(SimulationParameters& p);
    void computeTypeButtons(SimulationParameters& p);
    // void typeInitButton(Flags& flags);
};

#endif