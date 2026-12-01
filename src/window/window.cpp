#include "window/Window.hpp"

#include <iostream>
// #include <utility>

#ifdef _WIN32
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

struct Window::Impl
{
    // window is a pointer to a GLFWwindow. 
    GLFWwindow* window;
};

Window::Window(int width, int height, const char* title)
    // Ininitialize directly impl to nullptr which avoid body init -> more efficient
    : impl(nullptr) 
{
    if (!glfwInit())
    {
        std::cerr << "Failed to initialize GLFW\n";
        impl = nullptr;
        return;
    }

    // configure OpenGL 3.3 Core
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // Create window
    // Creates an object dynamically. It allows to manage it outside 
    // the scope. Otherwise the object would be destroyed after the 
    // scope. Delete it like: delete impl;
    // In one sentence: 
    // creating an object dynamically, and receiving a pointer to that object
    impl = new Impl;

    
    // GLFW creates the actual object/window internally 
    // and glfwCreateWindow() gives you a pointer to it.
    impl->window = glfwCreateWindow(
        width,
        height,
        title,
        nullptr,
        nullptr
    );

    // 4. Verification
    if (!impl->window)
    {
        std::cerr << "Failed to create GLFW window\n";
        delete impl;
        impl = nullptr;
        glfwTerminate();
        return;
    }

    glfwMakeContextCurrent(impl->window);

    // Initialize GLAD
    if (!gladLoadGL(glfwGetProcAddress))
    {
        std::cerr << "Failed to initialize GLAD\n";

        glfwDestroyWindow(impl->window);
        delete impl;
        impl = nullptr;

        glfwTerminate();
        return;
    }

    glfwSetWindowUserPointer(impl->window, this);

    glEnable(GL_DEPTH_TEST);

    //TODO CHECK IF NEEDED, WORKS WITHOUT IT...
    glfwSetFramebufferSizeCallback(
        impl->window,
        // nullptr
        framebufferSizeCallback
        // Window::framebufferSizeCallback
    );
}

Window::~Window()
{
    if (impl)
    {
        glfwDestroyWindow(impl->window);
        delete impl;
    }

    glfwTerminate();
}

bool Window::shouldClose() const 
// const to tell it won't modify the object
{
    return !impl || glfwWindowShouldClose(impl->window);
}

void Window::update()
{
    // Protects from construction fail
    if (!impl)
        return;

    // glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
    // glClear(GL_COLOR_BUFFER_BIT);
    
    glfwSwapBuffers(impl->window);
    glfwPollEvents();
}

bool Window::isKeyPressed(int key) const
{
    if (!impl)
        return false;

    return glfwGetKey(impl->window, key) == GLFW_PRESS;
}

// Should be checked 
void Window::processInput()
{
    if (!impl)
        return;

    if (glfwGetKey(impl->window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
    {
        glfwSetWindowShouldClose(impl->window, GLFW_TRUE);
    }
}

// Clear
void Window::clearBuffers()
{
    if (!impl)
        return;
    
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    
}

// Should be checked 
void Window::activateCursorCapture()
{
    if (!impl)
        return;

    glfwSetInputMode(impl->window, GLFW_CURSOR, GLFW_CURSOR_DISABLED); 
}


// Resize window when size changed
void Window::onResize(int width, int height)
{
    glViewport(0, 0, width, height);
}


void Window::framebufferSizeCallback(
    GLFWwindow* window,
    int width,
    int height
)
{
    Window* self = static_cast<Window*>(
        glfwGetWindowUserPointer(window)
    );

    if (self)
    {
        self->onResize(width, height);
    }
}

GLFWwindow* Window::getNativeWindow() const
{
    return impl ? impl->window : nullptr;
}

std::pair<int, int> Window::getFramebufferSize() const
{
    int width, height;
    glfwGetFramebufferSize(impl->window, &width, &height);
    return {width, height};
}