# ============================================================
# Neural Network Learning Lab - How Does a Neural Network Learn?
# R Shiny dashboard (single file).  Run with:  shiny::runApp()
# Needs: shiny, plotly, DT   and   sensor_dataset.csv in the same folder
# ============================================================
library(shiny)
library(plotly)
library(DT)

# ============================================================
# NEURAL NETWORK CORE - 3-5-4-2 feedforward network from scratch (base R)
#   * Hidden activation: ReLU or sigmoid (both hidden layers)
#   * Output: 2 sigmoid neurons (multi-label), binary cross-entropy
#   * Optimiser: mini-batch SGD (plain gradient descent, no momentum)
# ============================================================

FEATURES   <- c("temperature_c", "vibration_mm_s", "pressure_kpa")
TARGETS    <- c("overheat_alert", "fault_alert")
SPLIT_SEED <- 42              # fixed seed for the 70/15/15 split
ARCH       <- c(3, 5, 4, 2)   # required architecture

# ---------- activation functions ----------
sigmoid <- function(z) 1 / (1 + exp(-z))
relu    <- function(z) pmax(z, 0)

act_fn <- function(z, act) if (act == "relu") relu(z) else sigmoid(z)

# derivative g'(z); for sigmoid we use a*(1-a) where a = sigmoid(z)
act_deriv <- function(z, a, act) if (act == "relu") (z > 0) * 1 else a * (1 - a)

add_bias <- function(M, b) M + matrix(b, nrow = nrow(M), ncol = length(b), byrow = TRUE)

# ---------- initialisation ----------
# Glorot (Xavier) normal for both activations, so that ReLU vs sigmoid
# experiments start from IDENTICAL weights when the seed is the same.
# W1: 3x5, W2: 5x4, W3: 4x2   |   b1: 5, b2: 4, b3: 2
init_params <- function(seed) {
  set.seed(seed)
  W <- list(); b <- list()
  for (l in 1:3) {
    fan_in  <- ARCH[l]
    fan_out <- ARCH[l + 1]
    W[[l]] <- matrix(rnorm(fan_in * fan_out, 0, sqrt(2 / (fan_in + fan_out))),
                     nrow = fan_in, ncol = fan_out)
    b[[l]] <- rep(0, fan_out)
  }
  list(W = W, b = b)
}

# ---------- forward propagation ----------
# Z1 = X W1 + b1, A1 = g(Z1)
# Z2 = A1 W2 + b2, A2 = g(Z2)
# Z3 = A2 W3 + b3, Yhat = sigmoid(Z3)
forward <- function(X, p, act) {
  X  <- as.matrix(X)
  Z1 <- add_bias(X  %*% p$W[[1]], p$b[[1]]); A1 <- act_fn(Z1, act)
  Z2 <- add_bias(A1 %*% p$W[[2]], p$b[[2]]); A2 <- act_fn(Z2, act)
  Z3 <- add_bias(A2 %*% p$W[[3]], p$b[[3]]); Yhat <- sigmoid(Z3)
  list(X = X, Z1 = Z1, A1 = A1, Z2 = Z2, A2 = A2, Z3 = Z3, Yhat = Yhat)
}

# ---------- loss & metrics ----------
# Binary cross-entropy averaged over BOTH outputs and all observations
bce <- function(Y, Yhat) {
  eps  <- 1e-12
  Yhat <- pmin(pmax(Yhat, eps), 1 - eps)
  -mean(Y * log(Yhat) + (1 - Y) * log(1 - Yhat))
}

# binary accuracy averaged over both labels
bin_acc <- function(Y, Yhat, thr = 0.5) mean(((Yhat >= thr) * 1) == Y)

# ---------- back-propagation ----------
# dL/dZ3 = (Yhat - Y) / (n * 2)   (BCE + sigmoid output, averaged over n*2 entries)
backward <- function(Y, f, p, act) {
  n   <- nrow(Y)
  dZ3 <- (f$Yhat - Y) / (n * ncol(Y))
  dW3 <- t(f$A2) %*% dZ3;  db3 <- colSums(dZ3)
  
  dA2 <- dZ3 %*% t(p$W[[3]])
  dZ2 <- dA2 * act_deriv(f$Z2, f$A2, act)
  dW2 <- t(f$A1) %*% dZ2;  db2 <- colSums(dZ2)
  
  dA1 <- dZ2 %*% t(p$W[[2]])
  dZ1 <- dA1 * act_deriv(f$Z1, f$A1, act)
  dW1 <- t(f$X) %*% dZ1;   db1 <- colSums(dZ1)
  
  list(dW = list(dW1, dW2, dW3), db = list(db1, db2, db3))
}

# ---------- training loop (mini-batch SGD) ----------
# Records REAL per-epoch history: train/val loss, train/val accuracy, gradient norm.
# If start_epoch > 0 and hist is given, training CONTINUES an existing model.
train_model <- function(p, Xtr, Ytr, Xval, Yval, lr, epochs, act,
                        batch = 16, seed = 123, start_epoch = 0,
                        hist = NULL, progress = NULL) {
  set.seed(seed + start_epoch)           # reproducible mini-batch shuffling
  n    <- nrow(Xtr)
  rows <- vector("list", epochs)
  for (e in seq_len(epochs)) {
    idx <- sample(n)
    gsum <- 0; nb <- 0
    for (s in seq(1, n, by = batch)) {
      bi <- idx[s:min(s + batch - 1, n)]
      f  <- forward(Xtr[bi, , drop = FALSE], p, act)
      g  <- backward(Ytr[bi, , drop = FALSE], f, p, act)
      for (l in 1:3) {
        p$W[[l]] <- p$W[[l]] - lr * g$dW[[l]]
        p$b[[l]] <- p$b[[l]] - lr * g$db[[l]]
      }
      gsum <- gsum + sqrt(sum(unlist(g$dW)^2) + sum(unlist(g$db)^2))
      nb   <- nb + 1
    }
    ftr <- forward(Xtr,  p, act)
    fva <- forward(Xval, p, act)
    rows[[e]] <- data.frame(
      epoch      = start_epoch + e,
      train_loss = bce(Ytr,  ftr$Yhat),
      val_loss   = bce(Yval, fva$Yhat),
      train_acc  = bin_acc(Ytr,  ftr$Yhat),
      val_acc    = bin_acc(Yval, fva$Yhat),
      grad_norm  = gsum / nb
    )
    if (!is.null(progress) && e %% 5 == 0) progress(e / epochs)
  }
  list(params = p, history = rbind(hist, do.call(rbind, rows)))
}

# ---------- data preparation (reproducible split + leakage-free scaling) ----------
prepare_data <- function(d) {
  n    <- nrow(d)
  set.seed(SPLIT_SEED)
  idx  <- sample(n)
  n_tr <- round(0.70 * n)
  n_va <- round(0.15 * n)
  tr <- idx[1:n_tr]
  va <- idx[(n_tr + 1):(n_tr + n_va)]
  te <- idx[(n_tr + n_va + 1):n]
  
  mu  <- colMeans(d[tr, FEATURES])              # statistics from TRAIN only
  sdv <- apply(d[tr, FEATURES], 2, sd)
  scale_x <- function(M) sweep(sweep(as.matrix(M), 2, mu, "-"), 2, sdv, "/")
  
  list(d = d, tr = tr, va = va, te = te, mu = mu, sd = sdv, scale = scale_x,
       Xtr = scale_x(d[tr, FEATURES]), Ytr = as.matrix(d[tr, TARGETS]),
       Xva = scale_x(d[va, FEATURES]), Yva = as.matrix(d[va, TARGETS]),
       Xte = scale_x(d[te, FEATURES]), Yte = as.matrix(d[te, TARGETS]))
}

# ---------- automatic reading of the learning curves ----------
interpret_history <- function(h) {
  if (is.null(h) || nrow(h) < 5)
    return("Train the model (at least 5 epochs) to see an interpretation.")
  n  <- nrow(h); tl <- h$train_loss; vl <- h$val_loss
  w  <- min(max(5, floor(0.1 * n)), n - 1)
  rel_tr <- (tl[n - w] - tl[n]) / tl[n - w]       # recent relative improvement
  best   <- which.min(vl)
  last   <- tail(seq_len(n), min(n, 20))
  d      <- diff(tl[last])
  osc    <- sum(diff(sign(d)) != 0, na.rm = TRUE) / max(1, length(d) - 1)
  
  msg <- sprintf(paste0("Training loss went from %.4f (epoch %d) to %.4f (epoch %d); ",
                        "validation loss went from %.4f to %.4f. "),
                 tl[1], h$epoch[1], tl[n], h$epoch[n], vl[1], vl[n])
  if (best < n - max(5, floor(0.1 * n)) && vl[n] > 1.02 * vl[best] && tl[n] < tl[best]) {
    msg <- paste0(msg, sprintf(paste0("Possible OVERFITTING: validation loss was lowest at epoch %d (%.4f) ",
                                      "and has risen since, while training loss kept falling."),
                               h$epoch[best], vl[best]))
  } else if (osc > 0.4 && rel_tr < 0.05) {
    msg <- paste0(msg, "The training loss is OSCILLATING (it keeps going up and down) - ",
                  "the learning rate may be too large.")
  } else if (rel_tr < 0.01) {
    msg <- paste0(msg, sprintf("Learning has SLOWED / plateaued: the training loss improved by only %.2f%% over the last %d epochs.",
                               100 * rel_tr, w))
  } else {
    msg <- paste0(msg, sprintf("The model is still IMPROVING: training loss dropped %.1f%% over the last %d epochs.",
                               100 * rel_tr, w))
  }
  msg
}

# ============================================================
# DASHBOARD HELPERS
# ============================================================

# ---------- network diagram (Panel B) ----------
net_plot <- function(p, f, act, sel = NULL) {
  vals  <- list(f$X[1, ], f$A1[1, ], f$A2[1, ], f$Yhat[1, ])
  names_ <- list(c("temp (scaled)", "vib (scaled)", "press (scaled)"),
                 paste0("h1_", 1:5), paste0("h2_", 1:4),
                 c("P(overheat)", "P(fault)"))
  ypos  <- lapply(ARCH, function(n) rev(seq_len(n)) - (n + 1) / 2)
  maxw  <- max(abs(unlist(p$W)))
  pl <- plot_ly()
  for (l in 1:3) for (i in 1:ARCH[l]) for (j in 1:ARCH[l + 1]) {
    w <- p$W[[l]][i, j]
    pl <- add_segments(pl, x = l, xend = l + 1, y = ypos[[l]][i], yend = ypos[[l + 1]][j],
                       line = list(color = if (w >= 0) "rgba(214,39,40,0.55)" else "rgba(31,119,180,0.55)",
                                   width = 0.5 + 6 * abs(w) / maxw),
                       hoverinfo = "none", showlegend = FALSE)
  }
  for (k in 1:4) {
    v <- vals[[k]]
    pl <- add_markers(pl, x = rep(k, length(v)), y = ypos[[k]],
                      text = sprintf("%s = %.3f", names_[[k]], v), hoverinfo = "text",
                      marker = list(size = 34, color = v, colorscale = "Viridis",
                                    cmin = min(v), cmax = max(v) + 1e-9,
                                    line = list(color = "black", width = 1)),
                      showlegend = FALSE)
    pl <- add_text(pl, x = rep(k, length(v)), y = ypos[[k]] + 0.38,
                   text = sprintf("%.2f", v), textfont = list(size = 10),
                   hoverinfo = "none", showlegend = FALSE)
  }
  pl <- add_text(pl, x = rep(1, 3), y = ypos[[1]], text = c("Temp", "Vib", "Press"),
                 textposition = "middle left", hoverinfo = "none", showlegend = FALSE)
  pl <- add_text(pl, x = rep(4, 2), y = ypos[[4]], text = c("overheat", "fault"),
                 textposition = "middle right", hoverinfo = "none", showlegend = FALSE)
  if (!is.null(sel)) {
    k <- sel[1] + 1
    pl <- add_markers(pl, x = k, y = ypos[[k]][sel[2]], hoverinfo = "none", showlegend = FALSE,
                      marker = list(size = 48, color = "rgba(0,0,0,0)",
                                    line = list(color = "orange", width = 4)))
  }
  a <- toupper(act)
  tops <- c("Input (3)", paste0("Hidden 1 (5)<br>", a), paste0("Hidden 2 (4)<br>", a),
            "Output (2)<br>SIGMOID")
  layout(pl,
         xaxis = list(visible = FALSE, range = c(0.2, 4.8)),
         yaxis = list(visible = FALSE, range = c(-2.8, 3.9)),
         showlegend = FALSE, margin = list(l = 10, r = 10, t = 10, b = 10),
         annotations = lapply(1:4, function(k)
           list(x = k, y = 3.3, text = tops[k], showarrow = FALSE, font = list(size = 12)))) %>%
    config(displayModeBar = FALSE)
}

# ---------- evaluation helpers ----------
conf_matrix <- function(y, yhat) {
  table(Actual = factor(y, levels = 0:1), Predicted = factor(yhat, levels = 0:1))
}

run_experiments <- function(P, seed, batch, progress = NULL) {
  cfg <- data.frame(
    label  = c("LR 0.001", "LR 0.01 (baseline)", "LR 0.1", "Sigmoid hidden", "20 epochs", "300 epochs"),
    exp    = c("1", "1,2,3", "1", "2", "3", "3"),
    lr     = c(0.001, 0.01, 0.1, 0.01, 0.01, 0.01),
    epochs = c(100, 100, 100, 100, 20, 300),
    act    = c("relu", "relu", "relu", "sigmoid", "relu", "relu"),
    stringsAsFactors = FALSE)
  res <- list(); curves <- list()
  for (i in seq_len(nrow(cfg))) {
    p0 <- init_params(seed)                       # SAME initial weights for every run
    r  <- train_model(p0, P$Xtr, P$Ytr, P$Xva, P$Yva, lr = cfg$lr[i], epochs = cfg$epochs[i],
                      act = cfg$act[i], batch = batch, seed = seed)
    h <- r$history; n <- nrow(h)
    res[[i]] <- data.frame(Experiment = cfg$exp[i], Configuration = cfg$label[i],
                           LearningRate = cfg$lr[i], Epochs = cfg$epochs[i],
                           HiddenActivation = toupper(cfg$act[i]),
                           TrainLoss = round(h$train_loss[n], 4), ValLoss = round(h$val_loss[n], 4),
                           TrainAcc = round(h$train_acc[n], 4), ValAcc = round(h$val_acc[n], 4),
                           BestValEpoch = h$epoch[which.min(h$val_loss)])
    curves[[i]] <- cbind(label = cfg$label[i], h)
    if (!is.null(progress)) progress(i / nrow(cfg))
  }
  list(table = do.call(rbind, res), curves = do.call(rbind, curves))
}

# ============================================================
# UI
# ============================================================
ui <- fluidPage(
  titlePanel("Neural Network Learning Lab \u2014 How Does a Neural Network Learn?"),
  sidebarLayout(
    sidebarPanel(width = 3,
                 h4("C. Training controls"),
                 sliderInput("lr", "Learning rate", min = 0.001, max = 0.1, value = 0.01, step = 0.001),
                 sliderInput("epochs", "Number of epochs", min = 20, max = 500, value = 100, step = 10),
                 radioButtons("act", "Hidden activation", c("ReLU" = "relu", "Sigmoid" = "sigmoid"), inline = TRUE),
                 numericInput("seed", "Random seed (initial weights + shuffling)", 123, min = 1, step = 1),
                 numericInput("batch", "Mini-batch size (SGD)", 16, min = 1, max = 126, step = 1),
                 radioButtons("mode", "Training mode",
                              c("Fresh start (same initial weights for the same seed)" = "fresh",
                                "Continue training the current model" = "continue")),
                 sliderInput("thr", "Decision threshold", min = 0.1, max = 0.9, value = 0.5, step = 0.05),
                 fluidRow(column(6, actionButton("train", "Train / Retrain", class = "btn-primary", width = "100%")),
                          column(6, actionButton("reset", "Reset", width = "100%"))),
                 br(), uiOutput("status"),
                 hr(),
                 helpText("Optimiser: mini-batch SGD (no momentum). Loss: binary cross-entropy averaged over",
                          "both outputs and all observations. Split 70/15/15 with seed 42; scaling uses training statistics only.")
    ),
    mainPanel(width = 9,
              tabsetPanel(
                # ---------------- Panel A ----------------
                tabPanel("A. Data",
                         br(), fileInput("csv", "Load a different CSV (optional; default: sensor_dataset.csv)", accept = ".csv"),
                         verbatimTextOutput("dims"),
                         DTOutput("preview"),
                         h4("Input feature distributions"), plotlyOutput("hists", height = 280),
                         fluidRow(
                           column(6, h4("Output target frequencies"), tableOutput("target_tab")),
                           column(6, h4("Label combinations"), plotlyOutput("combo_plot", height = 250))),
                         fluidRow(
                           column(6, h4("Train / validation / test split"), tableOutput("split_tab")),
                           column(6, h4("Standardisation (training statistics only)"), tableOutput("scale_tab")))
                ),
                # ---------------- Panel B ----------------
                tabPanel("B. Network",
                         br(),
                         fluidRow(
                           column(4, uiOutput("sample_ui")),
                           column(3, selectInput("nlayer", "Inspect layer", c("Hidden 1" = 1, "Hidden 2" = 2, "Output" = 3))),
                           column(2, numericInput("nidx", "Neuron #", 1, min = 1, max = 5, step = 1))),
                         plotlyOutput("net", height = 430),
                         helpText("Line colour: red = positive weight, blue = negative weight; thickness = |weight|.",
                                  "Node colour/number = activation for the selected sample (inputs are standardised). Orange ring = inspected neuron."),
                         fluidRow(
                           column(6, h4("Prediction for this sample"), tableOutput("sample_pred"),
                                  h4("Weight / bias shapes"), verbatimTextOutput("shapes")),
                           column(6, h4("Intermediate calculation (NOT the prediction, unless Output layer)"),
                                  verbatimTextOutput("trace"))),
                         h4("Current weights and biases"), verbatimTextOutput("weights")
                ),
                # ---------------- Panel D ----------------
                tabPanel("D. Learning curves",
                         br(), plotlyOutput("loss_plot", height = 340),
                         h4("Latest epoch"), tableOutput("metrics"),
                         h4("Interpretation of the curves"), textOutput("interp"),
                         fluidRow(column(6, plotlyOutput("acc_plot", height = 250)),
                                  column(6, plotlyOutput("grad_plot", height = 250))),
                         br(), downloadButton("dl_hist", "Download training history (CSV)")
                ),
                # ---------------- Panel E ----------------
                tabPanel("E. Predictions",
                         br(),
                         fluidRow(
                           column(5, h4("Live prediction inputs"), uiOutput("pred_inputs")),
                           column(7, h4("Predicted probabilities and alerts"), tableOutput("live_pred"),
                                  helpText("Manual inputs are standardised with the TRAINING mean/sd before prediction."))),
                         hr(),
                         h4("Test-set performance"),
                         helpText("Choose your settings using the training/validation curves first, then press the button once."),
                         actionButton("eval_test", "Evaluate current model on test set (27 rows)"),
                         br(), br(), tableOutput("test_summary"),
                         fluidRow(column(6, h5("Confusion matrix - overheat_alert"), verbatimTextOutput("cm1")),
                                  column(6, h5("Confusion matrix - fault_alert"), verbatimTextOutput("cm2")))
                ),
                # ---------------- Panel F ----------------
                tabPanel("F. Experiments",
                         br(),
                         p("Runs 6 configurations (the baseline is shared) with the SAME split, SAME seed, SAME initial weights,",
                           "SAME mini-batch size and the SAME optimiser. Only the setting being studied changes."),
                         actionButton("run_exp", "Run all experiments", class = "btn-primary"),
                         downloadButton("dl_exp", "Download results (CSV)"),
                         br(), br(), DTOutput("exp_table"),
                         radioButtons("exp_metric", "Curve to compare", c("Validation loss" = "val_loss", "Training loss" = "train_loss"), inline = TRUE),
                         plotlyOutput("exp_plot", height = 360),
                         h4("Automatic summary"), htmlOutput("exp_text")
                ),
                # ---------------- Report help ----------------
                tabPanel("Report guide",
                         br(),
                         tags$ol(
                           tags$li("Learning rate 0.001 vs 0.1: use Panel F, compare the three LR curves (speed, stability, final validation loss)."),
                           tags$li("ReLU vs sigmoid: Panel F experiment 2 - discuss gradient size, saturation, dead neurons."),
                           tags$li("More epochs: Panel F experiment 3 + Panel D - look for the epoch where validation loss is lowest."),
                           tags$li("Trace one machine: Panel B - select a sample, inspect a hidden neuron, then the Output layer."),
                           tags$li("Two sigmoid outputs: the alerts are independent, so (1,1) is possible; softmax forces probabilities to sum to 1."))
                )
              )
    )
  )
)

# ============================================================
# SERVER
# ============================================================
server <- function(input, output, session) {
  
  rv <- reactiveValues(params = init_params(123), act = "relu", history = NULL, epochs_done = 0,
                       status = "Idle: freshly initialised, untrained (seed 123)", state = "idle",
                       test = NULL, exp = NULL)
  
  # ---- data ----
  dat <- reactive({
    path <- if (!is.null(input$csv)) input$csv$datapath else "sensor_dataset.csv"
    validate(need(file.exists(path), "sensor_dataset.csv not found. Put it in the app folder or upload it above."))
    d <- read.csv(path, stringsAsFactors = FALSE)
    validate(need(all(c("machine_id", FEATURES, TARGETS) %in% names(d)),
                  "CSV must contain machine_id, temperature_c, vibration_mm_s, pressure_kpa, overheat_alert, fault_alert."))
    d
  })
  prep <- reactive(prepare_data(dat()))
  
  # ---- Panel A ----
  output$dims   <- renderText({ d <- dat(); sprintf("Rows: %d   Columns: %d", nrow(d), ncol(d)) })
  output$preview <- renderDT(datatable(head(dat(), 10), options = list(dom = "t", pageLength = 10), rownames = FALSE))
  output$hists <- renderPlotly({
    d <- dat()
    ps <- lapply(FEATURES, function(f)
      plot_ly(x = d[[f]], type = "histogram", nbinsx = 20, showlegend = FALSE) %>%
        layout(xaxis = list(title = f), yaxis = list(title = "Count")))
    subplot(ps, nrows = 1, titleX = TRUE, titleY = TRUE, margin = 0.05)
  })
  output$target_tab <- renderTable({
    d <- dat()
    data.frame(Target = TARGETS,
               Zeros = c(sum(d$overheat_alert == 0), sum(d$fault_alert == 0)),
               Ones  = c(sum(d$overheat_alert == 1), sum(d$fault_alert == 1)))
  })
  output$combo_plot <- renderPlotly({
    d <- dat()
    combo <- factor(paste0("(", d$overheat_alert, ",", d$fault_alert, ")"),
                    levels = c("(0,0)", "(1,0)", "(0,1)", "(1,1)"))
    tb <- table(combo)
    plot_ly(x = names(tb), y = as.integer(tb), type = "bar") %>%
      layout(xaxis = list(title = "(overheat, fault)"), yaxis = list(title = "Count"))
  })
  output$split_tab <- renderTable({
    P <- prep(); data.frame(Set = c("Train", "Validation", "Test"), Rows = c(length(P$tr), length(P$va), length(P$te)))
  })
  output$scale_tab <- renderTable({
    P <- prep(); data.frame(Feature = FEATURES, Mean = round(P$mu, 4), SD = round(P$sd, 4))
  })
  
  # ---- status ----
  output$status <- renderUI({
    col <- switch(rv$state, idle = "#6c757d", done = "#198754", warn = "#fd7e14")
    div(style = paste0("padding:8px;border-radius:6px;color:white;background:", col),
        strong(switch(rv$state, idle = "IDLE", done = "TRAINED", warn = "NOTE")), br(), rv$status)
  })
  
  # ---- Train ----
  observeEvent(input$train, {
    P <- prep(); act <- input$act; seed <- input$seed; mode <- input$mode
    if (mode == "continue" && (is.null(rv$history) || rv$act != act)) {
      showNotification("Cannot continue (no trained model, or activation changed) - starting fresh instead.", type = "warning")
      mode <- "fresh"
    }
    if (mode == "fresh") { p0 <- init_params(seed); h0 <- NULL; st <- 0
    } else { p0 <- rv$params; h0 <- rv$history; st <- rv$epochs_done }
    
    withProgress(message = "Training the network...", value = 0, {
      res <- train_model(p0, P$Xtr, P$Ytr, P$Xva, P$Yva, lr = input$lr, epochs = input$epochs,
                         act = act, batch = input$batch, seed = seed, start_epoch = st, hist = h0,
                         progress = function(f) setProgress(f))
    })
    rv$params <- res$params; rv$history <- res$history; rv$act <- act
    rv$epochs_done <- st + input$epochs; rv$test <- NULL; rv$state <- "done"
    rv$status <- sprintf("%s. Total epochs: %d | lr %.3f | %s | batch %d | seed %d.",
                         if (mode == "fresh") "Fresh start (re-initialised with the seed)" else "Continued from the existing model",
                         rv$epochs_done, input$lr, toupper(act), input$batch, seed)
  })
  observeEvent(input$reset, {
    rv$params <- init_params(input$seed); rv$history <- NULL; rv$epochs_done <- 0
    rv$act <- input$act; rv$test <- NULL; rv$state <- "idle"
    rv$status <- sprintf("Reset: freshly initialised, untrained (seed %d).", input$seed)
  })
  
  # ---- Panel B ----
  output$sample_ui <- renderUI({
    d <- dat(); selectInput("sample", "Select a machine", choices = setNames(seq_len(nrow(d)), d$machine_id))
  })
  sel_fw <- reactive({
    P <- prep(); i <- as.integer(req(input$sample))
    x <- P$scale(P$d[i, FEATURES, drop = FALSE])
    list(f = forward(x, rv$params, rv$act), i = i, row = P$d[i, ],
         set = if (i %in% P$tr) "train" else if (i %in% P$va) "validation" else "test")
  })
  sel_neuron <- reactive({
    l <- as.integer(input$nlayer); c(l, min(max(1, as.integer(input$nidx)), ARCH[l + 1]))
  })
  output$net <- renderPlotly({ s <- sel_fw(); net_plot(rv$params, s$f, rv$act, sel_neuron()) })
  output$sample_pred <- renderTable({
    s <- sel_fw(); pr <- s$f$Yhat[1, ]
    data.frame(Alert = TARGETS, Probability = round(pr, 4),
               Decision = as.integer(pr >= input$thr),
               Actual = as.integer(s$row[TARGETS]),
               Split = s$set)
  })
  output$shapes <- renderText(paste(
    sprintf("W1: %dx%d  b1: %d", nrow(rv$params$W[[1]]), ncol(rv$params$W[[1]]), length(rv$params$b[[1]])),
    sprintf("W2: %dx%d  b2: %d", nrow(rv$params$W[[2]]), ncol(rv$params$W[[2]]), length(rv$params$b[[2]])),
    sprintf("W3: %dx%d  b3: %d", nrow(rv$params$W[[3]]), ncol(rv$params$W[[3]]), length(rv$params$b[[3]])),
    sprintf("Hidden activation of the current model: %s", toupper(rv$act)), sep = "\n"))
  output$trace <- renderText({
    s <- sel_fw(); sn <- sel_neuron(); l <- sn[1]; j <- sn[2]
    W <- rv$params$W[[l]]; b <- rv$params$b[[l]][j]
    v   <- switch(l, s$f$X[1, ], s$f$A1[1, ], s$f$A2[1, ])
    lab <- switch(l, c("temp_scaled", "vib_scaled", "press_scaled"), paste0("a1_", 1:5), paste0("a2_", 1:4))
    z <- sum(v * W[, j]) + b
    if (l < 3) { a <- act_fn(z, rv$act); fn <- toupper(rv$act) } else { a <- sigmoid(z); fn <- "SIGMOID" }
    nm <- switch(l, paste0("Hidden 1, neuron ", j), paste0("Hidden 2, neuron ", j),
                 paste0("Output neuron ", j, " (", TARGETS[j], ")"))
    paste(c(nm, "",
            sprintf("  %-13s %8.4f  x  w = %8.4f  ->  %8.4f", lab, v, W[, j], v * W[, j]),
            sprintf("Sum of products   = %.4f", sum(v * W[, j])),
            sprintf("+ bias b          = %.4f", b),
            sprintf("z (weighted sum)  = %.4f", z),
            sprintf("a = %s(z)  = %.4f", fn, a),
            if (l == 3) "(this IS a predicted probability)" else "(intermediate activation, not a prediction)"),
          collapse = "\n")
  })
  output$weights <- renderPrint({
    for (l in 1:3) { cat(sprintf("W%d (%dx%d):\n", l, nrow(rv$params$W[[l]]), ncol(rv$params$W[[l]])))
      print(round(rv$params$W[[l]], 3)); cat(sprintf("b%d: ", l)); cat(round(rv$params$b[[l]], 3), "\n\n") }
  })
  
  # ---- Panel D ----
  output$loss_plot <- renderPlotly({
    h <- rv$history; validate(need(!is.null(h), "Press 'Train / Retrain' to record the learning curves."))
    plot_ly(h, x = ~epoch) %>%
      add_lines(y = ~train_loss, name = "Training loss") %>%
      add_lines(y = ~val_loss, name = "Validation loss") %>%
      layout(title = "Binary cross-entropy vs epoch", xaxis = list(title = "Epoch"),
             yaxis = list(title = "Binary cross-entropy"), legend = list(orientation = "h"))
  })
  output$metrics <- renderTable({
    h <- rv$history; req(h); n <- nrow(h)
    data.frame(Epoch = h$epoch[n], TrainLoss = round(h$train_loss[n], 4), ValLoss = round(h$val_loss[n], 4),
               TrainAcc = round(h$train_acc[n], 4), ValAcc = round(h$val_acc[n], 4),
               GradNorm = round(h$grad_norm[n], 5))
  })
  output$interp <- renderText(interpret_history(rv$history))
  output$acc_plot <- renderPlotly({
    h <- req(rv$history)
    plot_ly(h, x = ~epoch) %>% add_lines(y = ~train_acc, name = "Train") %>% add_lines(y = ~val_acc, name = "Validation") %>%
      layout(title = "Binary accuracy (avg over both labels)", xaxis = list(title = "Epoch"), yaxis = list(title = "Accuracy"),
             legend = list(orientation = "h"))
  })
  output$grad_plot <- renderPlotly({
    h <- req(rv$history)
    plot_ly(h, x = ~epoch, y = ~grad_norm, type = "scatter", mode = "lines", name = "Gradient norm") %>%
      layout(title = "Mean gradient norm per epoch", xaxis = list(title = "Epoch"), yaxis = list(title = "||gradient||"))
  })
  output$dl_hist <- downloadHandler(filename = function() "training_history.csv",
                                    content = function(file) write.csv(req(rv$history), file, row.names = FALSE))
  
  # ---- Panel E ----
  output$pred_inputs <- renderUI({
    d <- dat()
    tagList(lapply(FEATURES, function(f) {
      r <- range(d[[f]])
      sliderInput(paste0("in_", f), f, min = floor(r[1]), max = ceiling(r[2]), value = round(mean(d[[f]]), 1), step = 0.1)
    }))
  })
  output$live_pred <- renderTable({
    P <- prep(); req(input$in_temperature_c)
    x <- data.frame(temperature_c = input$in_temperature_c, vibration_mm_s = input$in_vibration_mm_s,
                    pressure_kpa = input$in_pressure_kpa)
    pr <- forward(P$scale(x), rv$params, rv$act)$Yhat[1, ]
    data.frame(Alert = c("Overheat alert", "Fault alert"), Probability = round(pr, 4),
               Threshold = input$thr, Decision = ifelse(pr >= input$thr, "ALERT (1)", "no alert (0)"))
  })
  observeEvent(input$eval_test, {
    P <- prep(); f <- forward(P$Xte, rv$params, rv$act); yh <- (f$Yhat >= input$thr) * 1
    rv$test <- list(
      summary = data.frame(Metric = c("Test BCE loss", "Binary accuracy (both labels)",
                                      "Accuracy - overheat_alert", "Accuracy - fault_alert", "Threshold", "Model"),
                           Value = c(round(bce(P$Yte, f$Yhat), 4), round(bin_acc(P$Yte, f$Yhat, input$thr), 4),
                                     round(mean(yh[, 1] == P$Yte[, 1]), 4), round(mean(yh[, 2] == P$Yte[, 2]), 4),
                                     input$thr, sprintf("%s, %d epochs trained", toupper(rv$act), rv$epochs_done))),
      cm1 = conf_matrix(P$Yte[, 1], yh[, 1]), cm2 = conf_matrix(P$Yte[, 2], yh[, 2]))
  })
  output$test_summary <- renderTable({ req(rv$test); rv$test$summary })
  output$cm1 <- renderPrint({ req(rv$test); print(rv$test$cm1) })
  output$cm2 <- renderPrint({ req(rv$test); print(rv$test$cm2) })
  
  # ---- Panel F ----
  observeEvent(input$run_exp, {
    P <- prep()
    withProgress(message = "Running experiments...", value = 0, {
      rv$exp <- run_experiments(P, input$seed, input$batch, progress = function(f) setProgress(f))
    })
  })
  output$exp_table <- renderDT({
    validate(need(!is.null(rv$exp), "Press 'Run all experiments'."))
    datatable(rv$exp$table, rownames = FALSE, options = list(dom = "t"))
  })
  output$exp_plot <- renderPlotly({
    req(rv$exp); cv <- rv$exp$curves; cv$y <- cv[[input$exp_metric]]
    plot_ly(cv, x = ~epoch, y = ~y, color = ~label, type = "scatter", mode = "lines") %>%
      layout(xaxis = list(title = "Epoch"), yaxis = list(title = "Binary cross-entropy"))
  })
  output$exp_text <- renderUI({
    req(rv$exp); t <- rv$exp$table; cv <- rv$exp$curves
    g <- function(lbl, col) t[[col]][t$Configuration == lbl]
    h300 <- cv[cv$label == "300 epochs", ]
    best <- h300$epoch[which.min(h300$val_loss)]
    HTML(paste0(
      "<b>Learning rate</b> (100 epochs, ReLU): final validation loss = ",
      g("LR 0.001", "ValLoss"), " (0.001), ", g("LR 0.01 (baseline)", "ValLoss"), " (0.01), ",
      g("LR 0.1", "ValLoss"), " (0.1).<br>",
      "<b>Activation</b> (lr 0.01, 100 epochs): ReLU validation loss = ", g("LR 0.01 (baseline)", "ValLoss"),
      ", sigmoid = ", g("Sigmoid hidden", "ValLoss"), ".<br>",
      "<b>Epochs</b> (lr 0.01, ReLU): validation loss = ", g("20 epochs", "ValLoss"), " (20), ",
      g("LR 0.01 (baseline)", "ValLoss"), " (100), ", g("300 epochs", "ValLoss"), " (300). ",
      "In the 300-epoch run the lowest validation loss occurred at epoch ", best, ".<br><br>",
      "<i>These numbers are generated from your actual runs. Write your own explanation in the report ",
      "(speed vs stability, saturation of sigmoid, overfitting evidence). Results change with seed.</i>"))
  })
  output$dl_exp <- downloadHandler(filename = function() "experiment_results.csv",
                                   content = function(file) write.csv(req(rv$exp)$table, file, row.names = FALSE))
}

shinyApp(ui, server)