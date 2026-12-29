import torch
import src.models.MLP as mlp
import numpy as np
import matplotlib.pyplot as plt
"""
The differential equation is du/dx = - u ; u(0) = 1
The analytical solve is e^{-x}.

В чем смысл эксперимента:
    Чтобы сравнивать, что-то нужно понимать, а как эти объекты себя ведут при различных обстоятельствах.

В чем эксперимент:
    Исследую поведение и сходимость MLP при различных параметрах эксперимента:
        1. Точки коллокации: их расположение и количество
        2. Отрезки 
        3. Количество скрытых слоев и их ширина
        4. Функции активации
        5. Количество эпох
Параметры сравнения:
    1. Значение PINNLoss на отрезке после обучения
    2. Визуальное сравнение графика
    3. Артефакты
    4. Веса (Попытка в интерпретацию)
    5. Скорость сходимости

Правила проведения сравнения:
    1. Делаю два прогона
    2. Сохраняю графики
    3. 

Эксперимент первый:
    Описание:
        Сравниваю поведение различных функций активации на двух группах конфигураций скрытых слоев.
    Параметры эксперимента:
        1. Точки коллокации(фикс.): равномерная сетка из 50 узлов
        2. Отрезок(фикс.): [0,2]
        3. Количество скрытых слоев (Две группы): Один слой (ширина 10), Три слоя (Ширина 10)
        4. Функции активации: ReLU, Tanh, Softplus, Sigmoid
    Гипотезы:
        1. Relu работать не будет, и скорее всего придем к константной функции из-за того, что производная RELU - это просто переключатель.
        2. Sigmoid и Tanh покажут сопоставимые результаты на обоих группах и расстояние между графиками итоговой функции не будет превышать 5 %.
        (Буду смотреть на разницу между значениями и делить её на нибольшее из двух занчений, потом выберу максимум)

        3. Отклонение Sigmoid и Tanh не буде превышать 1e-2 от целевой функции.

        Насчет Softplus не знаю.

        4. Разница в занчениях по группам по слоям не будет превышать 5%

    

"""
#################
# Подготовка к экспериментам / Написание общих функций
#################
LEARNING_RATE = 0.01
COUNT_OF_EPOCH = 2000
def reset_weights(model):
    for layer in model.modules():
        if hasattr(layer,"reset_parameters"):
            layer.reset_parameters()
    return model


def PINNLOSS(model, x_physics, x_init, u_init):
    """
    PL = Loss_physics + Loss_init 

    Параметры:
        model - модель
        x_physics - точки коллокации, где счиататся невязка
        x_init - Начальное условие (Аргумент)
        u_init -Начальное уловие (Значение)
    """
    x_physics.requires_grad_(True)
    u = model(x_physics)

    du_dt = torch.autograd.grad(
        outputs=u,
        inputs = x_physics,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    # Невязка уравнения
    physics_residual = du_dt + u
    loss_physics = torch.mean(physics_residual**2)

    # Невязка с начальными условиями
    u_pred_init = model(x_init)
    loss_init = torch.mean((u_pred_init - u_init)**2)
    return loss_init+loss_physics

def test_model(model, label, count_of_epoch, X_physics, x_init, u_init, x_test, flag_train = True, flag_log = False):
    """
    Обучение модели и вывод на график
    Параметры:
        model- модель
        label - подпись на графике
        count_of_epoch - количество эпох обучения
        X_physics - точки коллокации
        x_init - Начальное условие (Аргумент)
        u_init -Начальное уловие (Значение)
        x_test - Аргумент, где будет выводится занчение (!!!!!! Переписать)
        flag_train - Если True, то модель будет обучаться, иначе просто выведется график
    """
    if flag_train:
        optimizer =torch.optim.Adam(model.parameters(),lr = LEARNING_RATE)
        print(label)
        for epoch in range(count_of_epoch):
            optimizer.zero_grad()
            loss = PINNLOSS(model=model, x_physics=X_physics,x_init=x_init,u_init=u_init)
            loss.backward()
            optimizer.step()
            if flag_log and epoch %100==0 :
                print(f"Epoch {epoch:4d} | Loss {loss.item():.6f}")

    with torch.no_grad():
        u_pred = torch.tensor(model(x_test)).numpy()
    plt.plot(x_test, u_pred, label = label)


def train_model(model, label, count_of_epoch, X_physics, x_init, u_init, x_test, flag_log = False):
    """
    Обучение модели и вывод на график
    Параметры:
        model- модель
        label - подпись на графике
        count_of_epoch - количество эпох обучения
        X_physics - точки коллокации
        x_init - Начальное условие (Аргумент)
        u_init -Начальное уловие (Значение)
        x_test - Аргумент, где будет выводится занчение (!!!!!! Переписать)
        flag_train - Если True, то модель будет обучаться, иначе просто выведется график
    """
    with torch.no_grad():
        u_exact = torch.exp(-x_test)
    LOSS_ARRAY = []
    Error_array = []
    optimizer =torch.optim.Adam(model.parameters(),lr = LEARNING_RATE)
    print(label)
    for epoch in range(count_of_epoch):
        optimizer.zero_grad()
        loss = PINNLOSS(model=model, x_physics=X_physics,x_init=x_init,u_init=u_init)
        loss.backward()
        optimizer.step()
        LOSS_ARRAY.append(loss.item())
        with torch.no_grad():
            err = torch.max(torch.abs(u_exact - model(x_test))).item()
        Error_array.append(err)
        if flag_log and epoch %100==0 :
            print(f"Epoch {epoch:4d} | Loss {loss.item():.6f}| Error {Error_array[-1]:.6f}")
    return [LOSS_ARRAY, Error_array]



def max_difference_absolute_between_func(func_1, func_2, arg):
    f_1_values = func_1(arg)
    f_2_values = func_2(arg)
    return torch.max(abs(f_1_values - f_2_values)).item()
def max_difference_relative_between_func(func_1, func_2, arg):
    f_1_values = func_1(arg)
    f_2_values = func_2(arg)
    diff = abs(f_1_values - f_2_values)/torch.max(torch.cat((f_1_values.reshape(len(arg),1),f_2_values.reshape(len(arg),1)), dim=-1), axis = 1).values
    return torch.max(diff).item()
def max_difference_absolute_between_arrays(f_1_values, f_2_values):
    return np.max(abs(f_1_values - f_2_values)).item()
def max_difference_relative_between_arrays(f_1_values, f_2_values, arg):
    diff = abs(f_1_values - f_2_values)/np.max(np.cat((f_1_values.reshape(len(arg),1),f_2_values.reshape(len(arg),1)), dim=-1), axis = 1).values
    return torch.max(diff).item()
def init_plt(x_init, u_init, x_physics:torch.tensor):
    plt.scatter(x_init,u_init,color = "red", zorder = 5, label = "Начальное условие")
    plt.scatter(x_physics.detach().numpy(), np.exp(-x_physics.detach().numpy()),color = "blue", zorder = 3, label = "Точное решение в точках коллокации")
    plt.xlabel("x")
    plt.ylabel("u(x)")
    plt.legend()
    plt.grid(True)


def make_mlp(activation, hidden_dims):
    return lambda: mlp.MLP(input_dim=1, hidden_dims=hidden_dims, output_dim=1, activation = activation, dropout=0.0)

FACTORIES = {
    "Tanh_1": make_mlp(torch.nn.Tanh, [9]),
    "Sigmoid_1":  make_mlp(torch.nn.Sigmoid, [9]),
    "ReLU_1":  make_mlp(torch.nn.ReLU, [9]),
    "Softplus_1":  make_mlp(torch.nn.Softplus, [9]),
    "Tanh_3": make_mlp(torch.nn.Tanh, [3,3,3]),
    "Sigmoid_3":  make_mlp(torch.nn.Sigmoid, [3,3,3]),
    "ReLU_3":  make_mlp(torch.nn.ReLU, [3,3,3]),
    "Softplus_3":  make_mlp(torch.nn.Softplus, [3,3,3]),
}
def run_single(model_factory, count_of_epoch, X_physics, x_init, u_init,x_test, seed,label, flag_log = False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_factory()
    Loss, Error = train_model(model=model, label = label, count_of_epoch=count_of_epoch, X_physics=X_physics,x_init=x_init,u_init=u_init,x_test=x_test, flag_log=flag_log )
    return [model ,Loss, Error]

def run_multiseed(model_factory, count_of_epoch, X_physics, x_init, u_init,x_test, seeds,label, flags_log = False):
    Losses, Errors, Models = [],[],[]
    if isinstance(flags_log, bool): flags_log = [flags_log]*len(seeds)
    elif len(flags_log) != len(seeds): raise IndexError("Несоответствие длины массива режима логирования и массива сидов")
    for seed, flag_log in zip(seeds,flags_log):
        m,l,e = run_single(model_factory=model_factory, count_of_epoch=count_of_epoch, X_physics=X_physics, x_init=x_init,x_test=x_test,seed=seed, label = f"seed = {seed}: {label}",u_init=u_init, flag_log=flag_log)
        Losses.append(l)
        Errors.append(e)
        Models.append(m)
    return Models, np.stack(Losses), np.stack(Errors)
def plot_mean_std(data,x, label, color = None, alpha = 0.2):
    mean = np.mean(data, axis = 0).reshape(-1)
    std = np.std(data, axis = 0).reshape(-1)
    x = x.reshape(-1)
    line, = plt.plot(x, mean, label = label, color=color)
    plt.fill_between(x, mean - std, mean+std, alpha =alpha, color=line.get_color())
def all_solves(models, x_test):
    with torch.no_grad(): solves = [m(x_test).detach().numpy() for m in models]
    return solves
def mean_solve(solves):
    return np.mean(solves, axis = 0).reshape(-1)
def std_solve(solves):
    return np.std(solves, axis = 0).reshape(-1)
def train_group(factories, count_of_epoch, X_physics, x_init, u_init, x_test, seeds, flags_log ):
    group = {}
    for key, factory in factories.items():
        Models, Losses, Errors = run_multiseed(model_factory=factory, count_of_epoch=count_of_epoch, X_physics=X_physics, x_init=x_init,u_init=u_init,x_test=x_test,seeds=seeds,label = key,flags_log=flags_log)
        group[key+"_COE:"+str(count_of_epoch)] = {
            "Models": Models,
            "Losses": Losses,
            "Errors": Errors,
            "Solves": all_solves(Models,x_test)
        }
    return group
def chart_of_the_group(group,  label, u_test = None, x_test = None,x_init = None, u_init = None, x_physics = None, mode = "Losses"):
    plt.figure(figsize=(8,4), label=label)
    match mode:
        case "Losses":
            for key, value in group.items(): plot_mean_std(value["Losses"], np.arange(len(value["Losses"][0])), label=key)
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True)
            plt.show()
        case "Errors":
            for key, value in group.items(): plot_mean_std(value["Errors"], np.arange(len(value["Errors"][0])), label=key)
            plt.xlabel("Epoch")
            plt.ylabel("Errors")
            plt.legend()
            plt.grid(True)
            plt.show()
        case "Solves":
            plt.plot(x_test,u_test, label = "Точное решение")
            for key, value in group.items(): plot_mean_std(value["Solves"],x_test , label=key)
            init_plt(x_init=x_init, u_init=u_init, x_physics=x_physics)
            plt.show()

def info_about_group(group, label, u_test):
    print(label)
    print("Absolute difference: ")
    for key, value in group.items():
        print(f"{key}: {max_difference_absolute_between_arrays(mean_solve(value["Solves"]), u_test)} ±  {np.mean(std_solve(value["Solves"])**2)**.5} ")
def all_info_about_group(group, label, u_test, x_test, x_physics,x_init, u_init, number_of_exp):
    chart_of_the_group(group, label = f"{label} Loss", mode = "Losses")
    chart_of_the_group(group, label= f"{label} Error", mode = "Errors")
    chart_of_the_group(group, label= f"{label} Solve", u_test=u_test, x_test=x_test,x_physics=x_physics,x_init=x_init, u_init=u_init, mode = "Solves")
    info_about_group(group, label = f"Exp{number_of_exp} {label}", u_test = u_test)

"""

# Эксперимент 1

Параметры эксперимента:
        1. Точки коллокации(фикс.): равномерная сетка из 50 узлов
        2. Отрезок(фикс.): [0,2]
        3. Количество скрытых слоев (Две группы): Один слой (ширина 9), Три слоя (Ширина 3)
        4. Функции активации: ReLU, Tanh, Softplus, Sigmoid
"""
# Данные
START_POINT = 0
END_POINT = 2
COUNT_OF_COOLOCATION_POINT = 50
COUNT_OF_TEST_POINT = 300
SEEDS = [1,52]#,67,69,89]
FLAGS_LOG = [False,True]#,False,False,False]

X_colocation = torch.linspace(START_POINT,END_POINT,COUNT_OF_COOLOCATION_POINT).view(-1,1)
X_test = torch.linspace(START_POINT,END_POINT, COUNT_OF_TEST_POINT).view(-1,1)
with torch.no_grad(): U_test = torch.exp(-X_test).ravel().numpy()
x_init = torch.tensor([0.0])
u_init = torch.tensor([1.0])
EPOCHS = np.arange(COUNT_OF_EPOCH)
GROUP = train_group(FACTORIES, COUNT_OF_EPOCH,X_colocation,x_init,u_init,X_test,SEEDS,FLAGS_LOG)
# Сравнение однослойных
ONE_LAYER_KEYS = [f"Tanh_1_COE:{COUNT_OF_EPOCH}",f"ReLU_1_COE:{COUNT_OF_EPOCH}",f"Sigmoid_1_COE:{COUNT_OF_EPOCH}",f"Softplus_1_COE:{COUNT_OF_EPOCH}"]
ONE_LAYER_GROUP = {k: GROUP[k] for k in ONE_LAYER_KEYS}
all_info_about_group(ONE_LAYER_GROUP, label = "One_layer", u_test=U_test, x_test=X_test, x_physics=X_colocation, x_init=x_init, u_init=u_init, number_of_exp=1)
# Сравнение трехслойных
THREE_LAYERS_KEYS = [f"Tanh_3_COE:{COUNT_OF_EPOCH}",f"ReLU_3_COE:{COUNT_OF_EPOCH}",f"Sigmoid_3_COE:{COUNT_OF_EPOCH}",f"Softplus_3_COE:{COUNT_OF_EPOCH}"]
THREE_LAYERS_GROUP = {k: GROUP[k] for k in THREE_LAYERS_KEYS}
all_info_about_group(THREE_LAYERS_GROUP, label = "Three_layers", u_test=U_test, x_test=X_test, x_physics=X_colocation,x_init=x_init, u_init=u_init, number_of_exp=1)
# Сравнение Tanh
TANH_KEYS = [f"Tanh_1_COE:{COUNT_OF_EPOCH}", f"Tanh_3_COE:{COUNT_OF_EPOCH}"]
TANH_GROUP = {k: GROUP[k] for k in TANH_KEYS}
all_info_about_group(TANH_GROUP, label = "Tanh", u_test=U_test, x_test=X_test, x_physics=X_colocation,x_init=x_init, u_init=u_init, number_of_exp=1)
# Сравнение SIGMOID
SIGMOID_KEYS = [f"Sigmoid_1_COE:{COUNT_OF_EPOCH}", f"Sigmoid_3_COE:{COUNT_OF_EPOCH}"]
SIGMOID_GROUP = {k: GROUP[k] for k in SIGMOID_KEYS}
all_info_about_group(SIGMOID_GROUP, label = "Sigmoid", u_test=U_test, x_test=X_test, x_physics=X_colocation,x_init=x_init, u_init=u_init, number_of_exp=1)
# Сравнение ReLU
RELU_KEYS = [f"ReLU_1_COE:{COUNT_OF_EPOCH}", f"ReLU_3_COE:{COUNT_OF_EPOCH}"]
RELU_GROUP = {k: GROUP[k] for k in RELU_KEYS}
all_info_about_group(RELU_GROUP, label = "ReLU", u_test=U_test, x_test=X_test, x_physics=X_colocation,x_init=x_init, u_init=u_init, number_of_exp=1)
# Сравнение Softplus
SOFTPLUS_KEYS = [f"Softplus_1_COE:{COUNT_OF_EPOCH}", f"Softplus_3_COE:{COUNT_OF_EPOCH}"]
SOFTPLUS_GROUP = {k: GROUP[k] for k in SOFTPLUS_KEYS}
all_info_about_group(SOFTPLUS_GROUP, label = "Softplus", u_test=U_test, x_test=X_test, x_physics=X_colocation,x_init=x_init, u_init=u_init, number_of_exp=1)
