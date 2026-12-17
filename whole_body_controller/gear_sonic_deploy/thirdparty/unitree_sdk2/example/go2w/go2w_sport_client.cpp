#include <iostream>
#include <string>
#include <chrono>
#include <mutex>
#include <thread>
#include <pthread.h>
#include <stdexcept>
#include <unitree/robot/go2/sport/sport_client.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#define TOPIC_HIGHSTATE "rt/lf/sportmodestate"

using namespace std;

// Test options
struct TestOption
{
    std::string name; // name
    int id;           // id
};

const vector<TestOption> option_list =
    {{"damp", 0},        // damping
     {"stand_up", 1},    // stand up and lock
     {"stand_down", 2},  // lie down
     {"move", 3},        // velocity control
     {"stop_move", 4},   // stop moving
     {"speed_level", 5}, // speed level
     {"switch_gait", 6}, // switch gait
     {"get_state", 7},   // get state
     {"recovery", 8},    // recovery stand
     {"balance", 9}};    // balance stand

int ConvertToInt(const std::string &str)
{
    try
    {
        std::stoi(str); // try to convert the string to an integer
        return std::stoi(str);
    }
    catch (const std::invalid_argument &)
    {
        return -1; // string contains non-digit characters
    }
    catch (const std::out_of_range &)
    {
        return -1; // number is out of int range
    }
}

class UserInterface
{
public:
    UserInterface(){};
    ~UserInterface(){};

    void terminalHandle()
    {
        std::string input;
        std::getline(std::cin, input);

        // on input "list", print all test option names and ids
        if (input.compare("list") == 0)
        {
            for (TestOption option : option_list)
            {
                std::cout << option.name << ", id: " << option.id << std::endl;
            }
        }

        // if the input name or id is a known test option, record its name and id
        for (TestOption option : option_list)
        {
            if (input.compare(option.name) == 0 || ConvertToInt(input) == option.id)
            {
                test_option_->id = option.id;
                test_option_->name = option.name;
                std::cout << "Test: " << test_option_->name << ", test_id: " << test_option_->id << std::endl;
            }
        }
    };

    // pointer to the function under test
    TestOption *test_option_;
};

void HighStateHandler(const void *message)
{
    unitree_go::msg::dds_::SportModeState_ hs = *(unitree_go::msg::dds_::SportModeState_ *)message;

    //  std::cout << "mode: " << (int)hs.mode() << ", "
    //            << "gait: " << (int)hs.gait_type() << ", "
    //            << "progress: " << hs.progress() << std::endl;
}

int main(int argc, char **argv)
{
    // initialize dds
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " networkInterface" << std::endl;
        exit(-1);
    }
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);

    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_> suber(TOPIC_HIGHSTATE);
    suber.InitChannel(HighStateHandler);

    // option under test
    TestOption test_option;
    test_option.id = 1;

    // initialize sportclient
    unitree::robot::go2::SportClient sport_client;
    sport_client.SetTimeout(20.0f);
    sport_client.Init();

    // initialize the user terminal
    UserInterface user_interface;
    // point user_interface.test_option_ to test_option to pass the terminal input
    user_interface.test_option_ = &test_option;

    std::cout << "Input \"list \" to list all test option ..." << std::endl;
    long res_count = 0;
    while (1)
    {
        auto time_start_trick = std::chrono::high_resolution_clock::now();
        static const constexpr auto dt = std::chrono::microseconds(20000); // 50Hz

        // wait for terminal input and parse it
        user_interface.terminalHandle();

        int res = 1;
        if (test_option.id == 0)
        {
            res = sport_client.Damp();
        }
        else if (test_option.id == 1)
        {
            res = sport_client.StandUp();
        }
        else if (test_option.id == 2)
        {
            res = sport_client.StandDown();
        }
        else if (test_option.id == 3)
        {
            // a single Move call moves the robot for 1 s, then it stops
            // calling Move in a loop keeps it moving; with no Move request for 1 s the robot stops automatically.
            res = sport_client.Move(0.5, 0, 0);
        }
        else if (test_option.id == 4)
        {
            res = sport_client.StopMove();
        }
        else if (test_option.id == 5)
        {
            res = sport_client.SpeedLevel(1);
        }
        else if (test_option.id == 6)
        {
            // res = sport_client.SwitchGait(1);
        }
        else if (test_option.id == 7)
        {
            // std::map<std::string, std::string> state_map;
            // std::vector<std::string> state_name = {"speedLevel", "gait "};
            // res = sport_client.GetState(state_name, state_map);
            // std::cout << "Speed level: " << state_map["speedLevel"] << ", Gait: " << state_map["gait"] << std::endl;
        }
        else if (test_option.id == 8)
        {
            res = sport_client.RecoveryStand();
        }
        else if (test_option.id == 9)
        {
            res = sport_client.BalanceStand();
        }

        if (res < 0)
        {
            res_count += 1;
            std::cout << "Request error for: " << option_list[test_option.id].name << ", code: " << res << ", count: " << res_count << std::endl;
        }
        else
        {
            res_count = 0;
            std::cout << "Request successed: " << option_list[test_option.id].name << ", code: " << res << std::endl;
        }
        std::this_thread::sleep_until(time_start_trick + dt);
    }
    return 0;
}