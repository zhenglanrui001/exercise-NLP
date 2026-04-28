print('欢迎来到：答题闯关挑战赛（输入q可随时退出）\n')

# 题目与答案
ques1, ans1 = 'Python用于输出的函数？', 'print'
ques2, ans2 = 'Python用于表示逻辑 并且 的关键字？', 'and'
ques3, ans3 = 'Python属于编译型还是解释型？', '解释型'

# 最多可尝试次数
max_tries = 3

# 总关卡数
total_levels = 3

# 是否处于可游戏状态
is_playing = True

for level in range(1, total_levels + 1):
    print(f'*************第{level}关**************')

    if level == 1:
        question, answer = ques1, ans1
    elif level == 2:
        question, answer = ques2, ans2
    elif level == 3:
        question, answer = ques3, ans3

    user_input = input(question)

    if user_input == answer:
        print('回答正确！\n')
    elif user_input == '':
        print('输入为空，请重新作答！\n')
    elif user_input == 'q':
        print('您已退出游戏！\n')
        break
    else:
        print('回答错误，您还有xx次机会！\n')
