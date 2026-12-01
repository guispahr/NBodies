#include "simulation/SimulationFactory.h"
#include "simulation/backend/PhysicsBackend.h"
#include "simulation/backend/BackendFactory.h"

#include <stdexcept>

template<int D, typename T>
std::unique_ptr<ISimulation>
makeSimulation(const SimulationParameters& p) //should remove reference
{
    using Sim = Simulation<D, T>;
    
    auto sim = std::make_unique<Sim>(p);

    // sim->setBackend(p);

    return sim;
}

std::unique_ptr<ISimulation>
createSimulation(const SimulationParameters& p)
{
    switch (p.dimension) {
    case Dimensions::D2:
        switch (p.precision) {
        case Precision::Float:
            return makeSimulation<2, float>(p);

        case Precision::Double:
            return makeSimulation<2, double>(p);
            // throw std::invalid_argument("Not implemented");
        }
        break;

    case Dimensions::D3:
        switch (p.precision) {
        case Precision::Float:
            return makeSimulation<3, float>(p);
            // throw std::invalid_argument("Not implemented");

        case Precision::Double:
            return makeSimulation<3, double>(p);
            // throw std::invalid_argument("Not implemented");
        }
        break;
    }

    throw std::invalid_argument("Unsupported simulation configuration");
}

std::unique_ptr<ISimulation>
createSimulation()
{
    const SimulationParameters p;

    switch (p.dimension) {
    case Dimensions::D2:
        switch (p.precision) {
        case Precision::Float:
            return makeSimulation<2, float>(p);

        case Precision::Double:
            return makeSimulation<2, double>(p);
            // throw std::invalid_argument("Not implemented");
        }
        break;

    case Dimensions::D3:
        switch (p.precision) {
        case Precision::Float:
            return makeSimulation<3, float>(p);
            // throw std::invalid_argument("Not implemented");

        case Precision::Double:
            return makeSimulation<3, double>(p);
            // throw std::invalid_argument("Not implemented");
        }
        break;
    }

    throw std::invalid_argument("Unsupported simulation configuration");
}


template std::unique_ptr<ISimulation>
makeSimulation<2, float>(const SimulationParameters&);

template std::unique_ptr<ISimulation>
makeSimulation<2, double>(const SimulationParameters&);

template std::unique_ptr<ISimulation>
makeSimulation<3, float>(const SimulationParameters&);

template std::unique_ptr<ISimulation>
makeSimulation<3, double>(const SimulationParameters&);