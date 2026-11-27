#ifndef GRAPHICS_H
#define GRAPHICS_H

#include <utility>

#include <glad/gl.h>
#include <GLFW/glfw3.h>

class Window
{
public:
    Window(int width, int height, const char* title);
    ~Window();

    // Return True if the window is closing
    bool shouldClose() const;

    // Update window display.
    void update();

    // Test if a key is pressed
    bool isKeyPressed(int key) const;

    // Process inputs from user (keyboard and mouse)
    void processInput();

    // Activate the capture of the cursors and hide it
    void activateCursorCapture();  

    // Getter used in the tutorial 
    GLFWwindow* getNativeWindow() const;

    // Clear colors and buffer
    void clearBuffers();

    std::pair<int, int> getFramebufferSize() const;


private:

    void onResize(int width, int height);

    // static method (can be called without "creating" object)
    static void framebufferSizeCallback(
        GLFWwindow* window, 
        int width,
        int height
    );
    
    // Pointer to Implementation
    struct Impl; // Instance of a structure
    Impl* impl; // pointer to Impl which is a structure
};

#endif