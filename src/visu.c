#include "../include/perceptron.h"
#include "../include/visu.h"
#include "../include/dataset.h"
void free_forward(float **f, int s);
#include <raylib.h>
#include <stdlib.h>
#include <math.h>

#define PANNEAU 340

static int actif = 0, pause_ = 0, pas = 20, duree = 45;
static long compteur = 0;
static int sel_l = -1, sel_j = 0;          /* neurone choisi au clic */
static float **ancien = NULL;              /* poids a l'affichage precedent */
static float *delta_moy = NULL;            /* |variation| moyenne par couche */

void visu_activer(void){
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
    InitWindow(1300, 760, "MLP - entrainement");
    SetTargetFPS(60);
    actif = 1;
}

static void visu_fermer(void){
    if(actif) CloseWindow();
    actif = 0;
}

static void mesurer_delta(Reseau *n){
    int premier = (ancien == NULL);
    if(premier){
        ancien = malloc(sizeof(float*) * n->nb_layer);
        delta_moy = calloc(n->nb_layer, sizeof(float));
        for(int l = 0; l < n->nb_layer; l++)
            ancien[l] = calloc(n->Layers[l]->nb_neuronnes * n->Layers[l]->dim, sizeof(float));
    }
    for(int l = 0; l < n->nb_layer; l++){
        Couche *c = n->Layers[l];
        float s = 0;
        for(int j = 0; j < c->nb_neuronnes; j++)
            for(int i = 0; i < c->dim; i++){
                int k = j * c->dim + i;
                s += fabsf(c->poids[j][i] - ancien[l][k]);
                ancien[l][k] = c->poids[j][i];
            }
        delta_moy[l] = premier ? 0 : s / (c->nb_neuronnes * c->dim);
    }
}

/* colonne 0 = entrees, colonne l+1 = couche l */
static Vector2 position(Reseau *n, int col, int j){
    int nb = col == 0 ? n->Layers[0]->dim : n->Layers[col-1]->nb_neuronnes;
    float larg = GetScreenWidth() - PANNEAU, haut = GetScreenHeight() - 110;
    float esp = haut / nb;
    if(esp > 110) esp = 110;
    return (Vector2){ 60 + col * (larg - 120) / n->nb_layer,
                      70 + haut / 2 + (j - (nb - 1) / 2.0f) * esp };
}

/* 0 = bleu sombre, 1 = orange */
static Color couleur(float v){
    if(v < 0) v = 0;
    if(v > 1) v = 1;
    return (Color){ 30 + 220*v, 50 + 110*v, 110 - 70*v, 255 };
}

static void panneau(Reseau *n, float *x, float **s, int l, int j){
    int px = GetScreenWidth() - PANNEAU + 10, y = 70;
    DrawRectangle(px - 10, 60, PANNEAU, GetScreenHeight(), (Color){28,30,40,255});
    if(l < 0){
        DrawText("Survole ou clique un neurone", px, y, 18, LIGHTGRAY);
        y += 40;
        DrawText("Variation moyenne des poids", px, y, 18, RAYWHITE);
        for(int c = 0; c < n->nb_layer; c++)
            DrawText(TextFormat("couche %d : %.2e", c+1, delta_moy[c]), px, y += 24, 18, LIGHTGRAY);
        return;
    }
    Couche *c = n->Layers[l];
    float *in = l == 0 ? x : s[l-1];
    float z = c->b[j];
    for(int i = 0; i < c->dim; i++) z += in[i] * c->poids[j][i];
    DrawText(TextFormat("Couche %d, neurone %d", l+1, j+1), px, y, 20, RAYWHITE);
    DrawText(TextFormat("biais = %+.4f\nz = %+.4f\nsortie = %.4f", c->b[j], z, s[l][j]), px, y + 30, 18, SKYBLUE);
    y += 110;
    DrawText("entree  x  poids  =  produit", px, y, 16, GRAY);
    int ligne = (GetScreenHeight() - y - 45) / (c->dim > 0 ? c->dim : 1);
    if(ligne > 20) ligne = 20;
    if(ligne < 11) ligne = 11;
    y += 22;
    for(int i = 0; i < c->dim && y < GetScreenHeight() - 20; i++, y += ligne)
        DrawText(TextFormat("x%-2d %+.3f  x  %+.3f  =  %+.3f", i+1, in[i], c->poids[j][i], in[i]*c->poids[j][i]),
                 px, y, ligne > 16 ? 16 : ligne, RAYWHITE);
}

/* phase : avancee du signal, de 0 a nb_layer */
static void dessiner(Reseau *n, float *x, float **s, float phase, const char *titre){
    Vector2 souris = GetMousePosition();
    int sur_l = -1, sur_j = 0;
    BeginDrawing();
    ClearBackground((Color){18,19,26,255});

    for(int l = 0; l < n->nb_layer; l++){
        Couche *c = n->Layers[l];
        for(int j = 0; j < c->nb_neuronnes; j++)
            for(int i = 0; i < c->dim; i++){
                Vector2 a = position(n, l, i), b = position(n, l+1, j);
                float w = c->poids[j][i], force = fabsf(w) / 4.0f;
                if(force > 1) force = 1;
                Color col = w >= 0 ? (Color){240,150,60,255} : (Color){70,150,240,255};
                DrawLineEx(a, b, 0.5f + 3.0f * force, Fade(col, 0.12f + 0.6f * force));
                float t = phase - l;
                if(t > 0 && t < 1){
                    float in = l == 0 ? x[i] : s[l-1][i];
                    float signal = fabsf(in * w);
                    if(signal > 1) signal = 1;
                    DrawCircleV((Vector2){a.x + (b.x-a.x)*t, a.y + (b.y-a.y)*t}, 1 + 3*signal, Fade(col, 0.3f + 0.7f*signal));
                }
            }
    }

    for(int col = 0; col <= n->nb_layer; col++){
        int nb = col == 0 ? n->Layers[0]->dim : n->Layers[col-1]->nb_neuronnes;
        float r = (GetScreenHeight() - 110) / (float)nb * 0.42f;
        if(r > 24) r = 24;
        for(int j = 0; j < nb; j++){
            Vector2 p = position(n, col, j);
            float v = col == 0 ? x[j] : s[col-1][j];
            int allume = phase >= col;
            DrawCircleV(p, r, allume ? couleur(v) : (Color){45,48,62,255});
            DrawCircleLines(p.x, p.y, r, LIGHTGRAY);
            if(allume && r >= 12){
                const char *t = TextFormat("%.2f", v);
                int taille = r >= 18 ? 14 : 10;
                DrawText(t, p.x - MeasureText(t, taille)/2, p.y - taille/2, taille, WHITE);
            }
            if(col > 0 && CheckCollisionPointCircle(souris, p, r + 1)){ sur_l = col-1; sur_j = j; }
        }
    }

    if(IsMouseButtonPressed(MOUSE_BUTTON_LEFT)){ sel_l = sur_l; sel_j = sur_j; }
    int l = sur_l >= 0 ? sur_l : sel_l, j = sur_l >= 0 ? sur_j : sel_j;
    if(l >= 0) DrawCircleLines(position(n, l+1, j).x, position(n, l+1, j).y, 27, YELLOW);
    panneau(n, x, s, l, j);

    DrawText(titre, 15, 12, 20, RAYWHITE);
    DrawText(TextFormat("ESPACE pause | DROITE pas a pas | HAUT/BAS 1 image tous les %d ex. | A/Z duree %d | ECHAP fermer%s",
             pas, duree, pause_ ? "  [PAUSE]" : ""), 15, 40, 16, GRAY);
    EndDrawing();
}

static void clavier(void){
    if(IsKeyPressed(KEY_SPACE)) pause_ = !pause_;
    if(IsKeyPressed(KEY_UP) && pas < 100000) pas *= 2;
    if(IsKeyPressed(KEY_DOWN) && pas > 1) pas /= 2;
    if(IsKeyPressed(KEY_A) && duree < 480) duree *= 2;
    if(IsKeyPressed(KEY_Z) && duree > 6) duree /= 2;
}

void visu_image(Reseau *n, float *x, int epoque, int exemple, int total, float acc){
    if(!actif || compteur++ % pas != 0) return;
    mesurer_delta(n);
    float **s = forward_network(n, x);
    const char *titre = TextFormat("Epoque %d | exemple %d/%d | acc %.2f %% | label %.0f | prediction %.3f",
        epoque, exemple+1, total, acc*100, x[n->Layers[0]->dim], s[n->nb_layer-1][0]);
    char copie[200];
    TextCopy(copie, titre);
    for(int f = 0; ; f++){
        if(WindowShouldClose()){ visu_fermer(); break; }
        clavier();
        float phase = (float)f / duree * n->nb_layer;
        dessiner(n, x, s, phase, copie);
        if(pause_ && IsKeyPressed(KEY_RIGHT)){ compteur = 0; break; }  /* exemple suivant */
        if(!pause_ && f >= duree) break;
    }
    free_forward(s, n->nb_layer);
}

/* Apres l'entrainement : la fenetre reste ouverte, DROITE change d'exemple */
void visu_fin(Reseau *n, Dataset *d, float acc){
    int i = 0;
    while(actif && !WindowShouldClose()){
        float **s = forward_network(n, d->data[i]);
        dessiner(n, d->data[i], s, n->nb_layer, TextFormat("Termine | acc %.2f %% | test %d/%d | label %.0f | prediction %.3f",
                 acc*100, i+1, d->n, d->data[i][d->dim-1], s[n->nb_layer-1][0]));
        free_forward(s, n->nb_layer);
        if(IsKeyPressed(KEY_RIGHT)) i = (i + 1) % d->n;
        if(IsKeyPressed(KEY_LEFT)) i = (i + d->n - 1) % d->n;
    }
    visu_fermer();
}